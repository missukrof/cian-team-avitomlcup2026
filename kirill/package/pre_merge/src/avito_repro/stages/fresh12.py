"""Stages of the ranker students and their pools in c36 (fresh12_1126 on the pod): frozen scripts of
vendor/source_snapshot/fresh12 run in <work>/fresh12/<root> with the python of the ranker environment.
Members, teachers and fine-tunes: configs/fresh12/c36.json; control md5: docs/FINAL.md.
"""

import json

from .workdir import REPO

CHAIN = REPO / 'configs/fresh12/c36.json'
C46A_CHAIN = REPO / 'configs/fresh12/c46a.json'
ZERO_CHAIN = REPO / 'configs/fresh12/c51b_zero_v3.json'
RANKER = 'fresh12/ranker'
ARTIFACTS = RANKER + '/artifacts'
SYNC = 'fresh12/agy/fresh_k3c3_sync'
SCORES = 'fresh12/hv_scores'
C46A = 'fresh12/c46a'
ZERO_V3 = 'fresh12/zero_v3'
PYTHON = '{work}/fresh12/ranker/env/bin/python'
PATHS_L4 = '{work}/fresh12/ranker/l4/paths_l4.toml'
FINETUNE_TAG = 'n2cpv3s3'
FRESH_DATA = 'fresh/fresh_1113/data'
FRESH2_DATA = 'fresh/fresh2_1117/data'
FRESH4_DATA = 'fresh/fresh4_1118/data'
FRESH7_DATA = 'fresh/fresh7_1120/data'
SPLITS = ('train', 'val', 'test')


def _threads(count: int) -> dict[str, str]:
    return {
        'OMP_NUM_THREADS': str(count),
        'NUMBA_NUM_THREADS': str(count),
        'POLARS_MAX_THREADS': str(count),
    }


def _stage(
    stage_id: str,
    script: str,
    argv: list[str],
    needs: list[str],
    makes: list[str],
    after: list[str],
    note: str,
    device: str = 'cpu',
    root: str = 'ranker',
    env: dict[str, str] | None = None,
    python: str = PYTHON,
    **extra: str,
) -> dict:
    """A stage run as `<python> <script> ...` in <work>/fresh12/<root>; python "" is the runner's."""
    return dict(
        id=stage_id,
        device=device,
        source='fresh12',
        root=root,
        script=script,
        **({'python': python} if python else {}),
        argv=list(argv),
        env={'PYTHONPATH': '{work}/' + RANKER + '/code', **(env or {})},
        needs=list(needs),
        makes=list(makes),
        after=list(after),
        note=note,
        **extra,
    )


def checkpoint(member: str) -> str:
    return f'{ARTIFACTS}/runs/checkpoints/{member}.pt'


def feature_stages() -> list[dict]:
    """Raw parquet -> flat arrays -> inputs of the networks and the extra inputs of the fine-tune."""
    flat = [f'{ARTIFACTS}/data/flat/{s}/cand_item_id.npy' for s in SPLITS]
    cache = f'{ARTIFACTS}/feature_cache'
    paths = {'AVITO_PATHS': PATHS_L4}
    return [
        _stage(
            'fresh12:flatten',
            'code/scripts/01_flatten.py',
            [],
            [],
            flat + [f'{ARTIFACTS}/data/flat/test/feeds.parquet'],
            [],
            'raw impressions -> flat arrays per split (polars, deterministic)',
            env={**paths, **_threads(12)},
        ),
        _stage(
            'fresh12:features',
            'code/scripts/02_build_features.py',
            ['counts', 'covisitation', 'context', 'exposure', 'exploration'] + ['--refit-proxy'],
            flat,
            [f'{cache}/{s}/it_hist_all_luo.npy' for s in SPLITS] + [f'{ARTIFACTS}/exploration/train_prandom.npz'],
            ['fresh12:flatten'],
            'inputs of the networks (80 min, 43 GB RAM); the position proxy is refitted',
            env={**paths, **_threads(12)},
        ),
        _stage(
            'fresh12:extras',
            'l4/hv_l4.py',
            ['code/scripts/02_build_features.py', 'extras', '--splits', 'val', 'test']
            + ['--out-dir', 'artifacts/extras_h100'],
            flat,
            [f'{ARTIFACTS}/extras_h100/{s}/centrality.npy' for s in ('val', 'test')],
            ['fresh12:flatten'],
            '31 extra inputs of the fine-tune on val and test (no trajectory encoder)',
            env={**paths, **_threads(12), 'OPENBLAS_NUM_THREADS': '1'},
        ),
        _stage(
            'fresh12:extras_merge',
            'l4/extras_merge.py',
            [],
            [f'{ARTIFACTS}/extras_h100/{s}/centrality.npy' for s in ('val', 'test')]
            + [f'{cache}/{s}/it_hist_all_luo.npy' for s in ('val', 'test')],
            [f'{cache}/{s}/centrality.npy' for s in ('val', 'test')],
            ['fresh12:extras', 'fresh12:features'],
            'copy the extras that the cache lacks; stored inputs are kept',
        ),
    ]


def training_stages(chain: dict) -> list[dict]:
    """The 18 networks in generation order, each teacher right after the members it averages."""
    stages, done = [], set()
    inputs = [f'{ARTIFACTS}/feature_cache/train/it_hist_all_luo.npy']
    inputs.append(f'{ARTIFACTS}/exploration/train_prandom.npz')

    def add_teacher(name: str) -> None:
        teacher = chain['teachers'][name]
        paths = '{work}/fresh12/' + teacher['paths']
        for dump in teacher['dumps']:
            if 'dump:' + dump in done:
                continue
            members = chain['dumps'][dump]
            stages.append(
                _stage(
                    'fresh12:dump:' + dump,
                    'code/scripts/05_build_teacher.py',
                    ['dump', *[f'artifacts/runs/checkpoints/{m}.pt' for m in members]]
                    + ['--out-file', f'artifacts/teachers/{dump}.npy'],
                    [checkpoint(m) for m in members],
                    [f'{ARTIFACTS}/teachers/{dump}.{suffix}' for suffix in ('npy', 'n')],
                    ['fresh12:train:' + m for m in members],
                    'sum of the train scores of ' + ', '.join(members),
                    device='gpu',
                    env={'AVITO_PATHS': paths},
                )
            )
            done.add('dump:' + dump)
        stages.append(
            _stage(
                'fresh12:teacher:' + name,
                'code/scripts/05_build_teacher.py',
                ['average', '{work}/fresh12/' + teacher['recipe']],
                [f'{ARTIFACTS}/teachers/{dump}.{suffix}' for dump in teacher['dumps'] for suffix in ('npy', 'n')],
                [f'{ARTIFACTS}/teachers/teacher_{name}.npy'],
                ['fresh12:dump:' + dump for dump in teacher['dumps']],
                f'teacher {name}: centred mean of the dumps',
                env={'AVITO_PATHS': paths},
            )
        )
        done.add('teacher:' + name)

    for record in chain['members']:
        teacher = record['teacher']
        needs, after = list(inputs), ['fresh12:features']
        paths = PATHS_L4
        if teacher:
            if 'teacher:' + teacher not in done:
                add_teacher(teacher)
            needs.append(f'{ARTIFACTS}/teachers/teacher_{teacher}.npy')
            after.append('fresh12:teacher:' + teacher)
            paths = '{work}/fresh12/' + chain['teachers'][teacher]['paths']
        wrapper = 'l4/hv_resume.py' if record['path'] == 'native' else 'l4/hv_l4.py'
        env = {'AVITO_PATHS': paths}
        if record['path'] == 'host':
            env.update(_threads(10))
        stages.append(
            _stage(
                'fresh12:train:' + record['member'],
                wrapper,
                [
                    'code/scripts/04_train_member.py',
                    '{work}/fresh12/' + record['recipe'],
                ]
                + ['--seed', str(record['seed']), '--member', record['member']],
                needs,
                [checkpoint(record['member'])],
                after,
                f'network {record["member"]} ({record["path"]} path'
                + (f', teacher {teacher})' if teacher else ', click labels)'),
                device='gpu',
                env=env,
            )
        )
    return stages


def finetune_stage(member: str, cache: str, paths: str, out_dir: str) -> dict:
    """07_finetune.py: 5 folds x 3 seeds on val; the test prediction is the mean of the 15 models."""
    argv = [
        'code/scripts/07_finetune.py',
        '--checkpoint',
        f'artifacts/runs/checkpoints/{member}.pt',
    ]
    argv += ['--member', member]
    root = SYNC if cache == 'sync' else f'{ARTIFACTS}/fresh_k3'
    if out_dir:
        argv += ['--out-dir', out_dir]
    return _stage(
        f'fresh12:ft_{cache}:{member}',
        'l4/hv_l4.py',
        argv,
        [checkpoint(member), f'{root}/paths.toml'],
        [f'{root}/runs/predictions/nn_{member}_{FINETUNE_TAG}_test.npy'],
        ['fresh12:train:' + member, 'fresh12:cache_' + cache],
        f'fine-tune of {member} on val with the {cache} cache',
        device='gpu',
        env={'AVITO_PATHS': paths, **_threads(4), 'OPENBLAS_NUM_THREADS': '1'},
    )


def load_chain() -> dict:
    return json.loads(CHAIN.read_text())


def pool_stages(chain: dict) -> list[dict]:
    """Refreshed history caches, fine-tunes on val and the pool g13 of c36."""
    k3 = f'{ARTIFACTS}/fresh_k3'
    k3c3 = f'{ARTIFACTS}/fresh_k3c3'
    val_test = [f'{ARTIFACTS}/feature_cache/{s}/centrality.npy' for s in ('val', 'test')]
    stages = [
        _stage(
            'fresh12:cache_k3',
            '../src/hist_refresh.py',
            ['build', '3'],
            val_test,
            [f'{k3}/paths.toml', f'{k3}/feature_cache/test/it_hist_all_luo.npy'],
            ['fresh12:extras_merge'],
            "it_hist_* of val/test with 3x the shows in other users' history snapshots",
            env={'AVITO_PATHS': PATHS_L4},
        ),
        _stage(
            'fresh12:cache_k3c3',
            '../src/covis_refresh.py',
            ['3', '3'],
            [f'{k3}/paths.toml'],
            [f'{k3c3}/feature_cache/test/seq_cv_invd20.npy'],
            ['fresh12:cache_k3'],
            'co-visitation inputs of val/test with the same refresh',
            env={
                'AVITO_PATHS': PATHS_L4,
                'NUMBA_NUM_THREADS': '8',
                'OMP_NUM_THREADS': '8',
            },
        ),
        _stage(
            'fresh12:cache_sync',
            '../agy/build_fresh_k3c3_sync.py',
            [],
            [f'{k3c3}/feature_cache/test/seq_cv_invd20.npy'],
            [f'{SYNC}/paths.toml'],
            ['fresh12:cache_k3c3'],
            'all 11 it_hist_* refreshed and their derived inputs recomputed (Gemini)',
            env={
                'AVITO_PATHS': PATHS_L4,
                'POLARS_MAX_THREADS': '4',
                'NUMBA_NUM_THREADS': '4',
            },
        ),
    ]
    k3_paths = '{work}/' + k3 + '/paths.toml'
    sync_paths = '{work}/' + SYNC + '/paths.toml'
    for member in chain['finetune_k3']:
        stages.append(finetune_stage(member, 'k3', k3_paths, 'artifacts/fresh_k3/runs'))
    for member in chain['finetune_sync']:
        stages.append(finetune_stage(member, 'sync', sync_paths, ''))
    pylib = {'PYTHONPATH': '{work}/fresh/fresh_1113/pylib'}
    flat = f'{ARTIFACTS}/data/flat/test/feeds.parquet'
    scores = {}  # pool or mix name -> its parquet, as fresh_ft.sh names them
    for pool in chain['g13']:
        scores[pool['name']] = f'{SCORES}/fk3_{pool["name"]}_f_test.parquet'
        files = [f'{k3}/runs/predictions/nn_{m}_{FINETUNE_TAG}_test.npy' for m in pool['members']]
        stages.append(
            _stage(
                f'fresh12:g13:{pool["name"]}',
                'l4/hv_scores.py',
                ['{work}/' + f for f in files] + ['test', '{work}/' + scores[pool['name']]],
                [*files, flat],
                [scores[pool['name']]],
                ['fresh12:ft_k3:' + m for m in pool['members']],
                'mean of the raw test scores of the networks, centred per feed',
                python='',
                env=pylib,
            )
        )
    for mix in chain['g13_mixes']:
        first, second = scores[mix['first']], scores[mix['second']]
        scores[mix['name']] = f'{SCORES}/fk3_{mix["name"]}_test.parquet'
        stages.append(
            _stage(
                f'fresh12:g13:{mix["name"]}',
                'l4/hv_mix.py',
                ['{work}/' + first, '{work}/' + second, str(mix['weight'])] + ['{work}/' + scores[mix['name']]],
                [first, second],
                [scores[mix['name']]],
                [f'fresh12:g13:{mix[k]}' for k in ('first', 'second')],
                f'(1 - {mix["weight"]}) z(first) + {mix["weight"]} z(second) per feed',
                python='',
                env=pylib,
            )
        )
    return stages


def f5_stages() -> list[dict]:
    """The five f5corr_pure models of c36: seed 7 (the base of the c36 blend) and seeds 17-47."""
    data = FRESH_DATA + '/feat'
    needs = [f'{data}/tr400_v1_{m}.npy' for m in ('K', 'X')]
    needs += [f'{data}/tr400_nn_full_c.npy', f'{data}/val_v1_names.json']
    after = ['fresh:pred_train_full_c', 'fresh:feat_tr400', 'fresh:feat_val']
    agy = {'PYTHONPATH': '{work}/fresh12/agy'}
    return [
        _stage(
            'fresh12:f5corr_pure',
            'train_f5corr_pure.py',
            [],
            needs,
            ['fresh12/agy/f5corr_pure_sc10.txt'],
            after,
            'LightGBM f5 correction on 19 dynamics of the item, f5, f4 and the hour (seed 7)',
            root='agy',
            env=agy,
            adapter='f5corr_pure',
        ),
        _stage(
            'fresh12:f5corr_pure5w',
            'train_f5corr_pure5w.py',
            [],
            needs,
            [f'fresh12/agy/f5corr_pure_sc10_s{seed}.txt' for seed in (17, 27, 37, 47)],
            after,
            'the same with seeds 17, 27, 37, 47 of the train worlds',
            root='agy',
            env=agy,
            adapter='f5corr_pure5w',
        ),
    ]


def build() -> list[dict]:
    chain = load_chain()
    stages = [*feature_stages(), *training_stages(chain), *pool_stages(chain)]
    return stages + f5_stages()


def _c46a_train_argv(model: dict) -> list[str]:
    argv = [
        '--name',
        model['name'],
        '--seed',
        str(model['seed']),
        '--d',
        str(model['d']),
        '--heads',
        str(model['heads']),
        '--nh',
        str(model['nh']),
        '--nc',
        str(model['nc']),
        '--drop',
        str(model['drop']),
        '--hmax',
        str(model['hmax']),
        '--lr',
        str(model['lr']),
        '--muon-mult',
        str(model['muon_mult']),
        '--epochs',
        str(model['epochs']),
        '--budget',
        str(model['budget']),
        '--bmax',
        str(model['bmax']),
        '--warm',
        str(model['warm']),
        '--eta',
        str(model['eta']),
        '--pos-w',
        str(model['pos_w']),
        '--ema',
        str(model['ema']),
        '--eval-every',
        str(model['eval_every']),
        '--workers',
        str(model['workers']),
        '--xf',
        model['xf'],
        '--xfr',
        model['xfr'],
        '--f5w-drop',
        str(model['f5w_drop']),
        '--covis-extra-drop',
        str(model['covis_extra_drop']),
        '--warm-teacher',
        f'{{work}}/{C46A}/feat/teacher_div16_cal_f16.npy',
        '--cold-teacher',
        f'{{work}}/{C46A}/feat/teacher_plight_f5wt_f16.npy',
        '--distill-weight',
        str(model['distill_weight']),
        '--distill-temperature',
        str(model['distill_temperature']),
        '--ep1-kill-gate',
        str(model['ep1_kill_gate']),
        '--prandom-path',
        f'{{work}}/{C46A}/feat/train_prandom_clean.npy',
    ]
    if model.get('cf'):
        argv.append('--cf')
    if model.get('compact_pos'):
        argv.append('--compact-pos')
    if model.get('predict_test'):
        argv.append('--predict-test')
    return argv


def c46a_stages() -> list[dict]:
    """Stages of c46a_ensk3_pure_add06: stat27, dual teachers, feat_k3, CADG V1 + TabR-Conv V2, K=3 inference."""
    cfg = json.loads(C46A_CHAIN.read_text())
    c46a_env = {'PYTHONPATH': '{work}/' + C46A}
    stat27_files = [f'{C46A}/feat/{s}_stat27.npy' for s in SPLITS]
    prandom_clean = f'{C46A}/feat/train_prandom_clean.npy'
    plight_f16 = f'{C46A}/feat/plight_a_nn7d_f16.npy'
    teacher_cold = f'{C46A}/feat/teacher_plight_f5wt_f16.npy'
    teacher_warm = f'{C46A}/feat/teacher_div16_cal_f16.npy'
    feat_k3_files = [f'{C46A}/feat_k3/{s}_{feat}_k3.npy' for s in ('val', 'test') for feat in ('ist2', 'covis2', 'cf')]
    stages = [
        _stage(
            'fresh12:stat27_plight',
            'build_stat27_plight.py',
            [],
            [
                f'{ARTIFACTS}/teachers/plight_a.npy',
                f'{ARTIFACTS}/feature_cache/train/it_hist_all_luo.npy',
                f'{ARTIFACTS}/exploration/train_prandom.npz',
                f'{FRESH_DATA}/train/c_item_id.npy',
            ],
            [*stat27_files, plight_f16, prandom_clean],
            ['fresh12:dump:plight_a', 'fresh12:features', 'fresh:prep'],
            '27 stationary ctx+skip_bank features, aligned plight_a teacher, and cleaned train_prandom',
            device='gpu',
            root='c46a',
            env=c46a_env,
        ),
        _stage(
            'fresh12:c46a_teachers',
            'build_c46a_teachers.py',
            [],
            [
                plight_f16,
                f'{FRESH4_DATA}/feat/train_f5wt.npy',
                f'{ARTIFACTS}/teachers/teacher_div16.npy',
            ],
            [teacher_cold, teacher_warm],
            ['fresh12:stat27_plight', 'fresh:f5wt', 'fresh12:teacher:div16'],
            '2-fold OOF f5wt residual teacher (teacher_plight_f5wt) and per-feed calibrated teacher_div16',
            root='c46a',
            env=c46a_env,
        ),
        _stage(
            'fresh12:feat_k3',
            'build_fresh_k3_feats.py',
            [],
            [
                f'{SYNC}/paths.toml',
                f'{FRESH_DATA}/feat/test_ist2.npy',
                f'{FRESH_DATA}/feat/test_covis2.npy',
                f'{FRESH_DATA}/feat/test_cf.npy',
            ],
            feat_k3_files,
            [
                'fresh12:cache_sync',
                'fresh:ist2',
                'fresh:covis2_test_train',
                'fresh:cf_train',
            ],
            'K=3 refreshed val/test ist2, covis2 and cf features for c46a and WarmC_p9_v33',
            root='c46a',
            env=c46a_env,
        ),
    ]
    train_needs = [
        *stat27_files,
        prandom_clean,
        teacher_cold,
        teacher_warm,
        f'{FRESH_DATA}/feat/train_covis2.npy',
        f'{FRESH2_DATA}/feat/train_ist2c.npy',
        f'{FRESH_DATA}/feat/train_cf.npy',
        f'{FRESH_DATA}/feat/test_f5w.npy',
        f'{FRESH4_DATA}/feat/train_f5wt.npy',
        f'{FRESH_DATA}/feat/train_prev2t.npy',
        f'{FRESH7_DATA}/matching/multigap/train.npy',
        f'{FRESH_DATA}/feat/val_clean_feed_mask.npy',
    ]
    train_after = [
        'fresh12:stat27_plight',
        'fresh12:c46a_teachers',
        'fresh:covis2_test_train',
        'fresh:ist2c',
        'fresh:cf_train',
        'fresh:f5w',
        'fresh:f5wt',
        'fresh:prev2t',
        'fresh:multigap',
        'fresh:clean_mask',
    ]
    k3_cfg = cfg['k3_infer']
    for model in cfg['models']:
        name = model['name']
        ckpt = f'{C46A}/runs/{name}/ema.pt'
        pred = f'{C46A}/runs/{name}/test_pred_ema_k3.npy'
        stages.append(
            _stage(
                f'fresh12:c46a_train:{name}',
                model['script'],
                _c46a_train_argv(model),
                train_needs,
                [ckpt],
                train_after,
                f'train-only {name} (0% val-FT, dual-teacher teacher_div16 + teacher_plight_f5wt)',
                device='gpu',
                root='c46a',
                env=c46a_env,
            )
        )
        stages.append(
            _stage(
                f'fresh12:c46a_infer_k3:{name}',
                k3_cfg['script'],
                [
                    '--run-name',
                    name,
                    '--arch',
                    model['arch'],
                    '--tags',
                    k3_cfg['tags'],
                    '--cf',
                    '--xf-norm',
                    k3_cfg['xf_norm'],
                    '--xfr',
                    k3_cfg['xfr'],
                    '--budget',
                    str(k3_cfg['budget']),
                    '--skip-vt',
                ],
                [ckpt, *feat_k3_files, f'{FRESH_DATA}/feat/val_clean_feed_mask.npy'],
                [pred],
                [f'fresh12:c46a_train:{name}', 'fresh12:feat_k3', 'fresh:clean_mask'],
                f'K=3 refreshed test inference of {name}',
                device='gpu',
                root='c46a',
                env=c46a_env,
            )
        )
    return stages


def _zero_v3_argv(member: dict, common: dict, stage_key: str, warm_ckpt: str | None) -> list[str]:
    scfg = member[stage_key]
    run_name = member['stage2'] if warm_ckpt else member['name']
    argv = [
        '--name',
        run_name,
        '--arch',
        member['arch'],
        '--seed',
        str(member['seed']),
        '--d-model',
        str(member['d_model']),
        '--n-heads',
        str(common['n_heads']),
        '--n-hist-layers',
        str(common['n_hist_layers']),
        '--n-cand-layers',
        str(common['n_cand_layers']),
        '--tabr-slots',
        str(common['tabr_slots']),
        '--ffn-mult',
        str(common['ffn_mult']),
        '--n-unet-layers',
        str(common['n_unet_layers']),
        '--dcn-layers',
        str(common['dcn_layers']),
        '--dcn-rank',
        str(common['dcn_rank']),
        '--dropout',
        str(member['dropout']),
        '--ab-feed-drop',
        str(common['ab_feed_drop']),
        '--ab-item-drop-min',
        str(common['ab_item_drop_min']),
        '--ab-item-drop-max',
        str(common['ab_item_drop_max']),
        '--classic-cf-feed-drop',
        str(common['classic_cf_feed_drop']),
        '--classic-cf-item-min',
        str(common['classic_cf_item_min']),
        '--classic-cf-item-max',
        str(common['classic_cf_item_max']),
        '--classic-prev-feed-drop',
        str(common['classic_prev_feed_drop']),
        '--f5-drop',
        str(common['f5_drop']),
        '--hist-drop',
        str(common['hist_drop']),
        '--lr',
        str(scfg['lr']),
        '--new-tower-lr',
        str(common['new_tower_lr']),
        '--weight-decay',
        str(member['weight_decay']),
        '--grad-clip',
        str(common['grad_clip']),
        '--epochs',
        str(scfg['epochs']),
        '--warmup-steps',
        str(scfg['warmup_steps']),
        '--min-lr-ratio',
        str(common['min_lr_ratio']),
        '--ema-decay',
        str(scfg['ema_decay']),
        '--emb-gpu',
        '--max-candidates',
        str(scfg['max_candidates']),
        '--max-feeds',
        str(scfg['max_feeds']),
        '--workers',
        str(common['workers']),
        '--pos-w',
        str(common['pos_w']),
        '--incat-w',
        str(common['incat_w']),
        '--ssl-w',
        str(common['ssl_w']),
        '--ssl-every',
        str(common['ssl_every']),
        '--ssl-cap',
        str(common['ssl_cap']),
        '--z-loss',
        str(common['z_loss']),
        '--eval-every-ep',
        str(common['eval_every_ep']),
        '--holdout-feeds',
        str(common['holdout_feeds']),
        '--train-subset-mode',
        scfg.get('train_subset_mode', 'full'),
    ]
    if member.get('tabr_key_scale'):
        argv.append('--tabr-key-scale')
    if scfg.get('token_budget'):
        argv += ['--token-budget', str(scfg['token_budget'])]
    if member.get('fast_stack'):
        argv += [
            '--fast-train',
            '--bucket-2d',
            '--cpp-loader',
            '--fused-opt',
            '--no-step-sync',
            '--compile-blocks',
            '--triton-kernels',
        ]
    if warm_ckpt:
        argv += ['--use-classic', '--warm-start-ckpt', warm_ckpt]
    else:
        argv.append('--skip-test')
    return argv


def zero_v3_stages() -> list[dict]:
    """Stages of WarmC_p9_v33 (9 zero-distillation models: 3 architectures x 3 seeds, 0% teacher/ist/val-FT)."""
    cfg = json.loads(ZERO_CHAIN.read_text())
    common = cfg['common']
    zero_env = {'PYTHONPATH': '{work}/' + ZERO_V3}
    cache = f'{ZERO_V3}/cache'
    prandom_fixed = f'{cache}/train_prandom_fixed_full.npy'
    row_maps = [
        f'{cache}/train_hv_to_fr.npy',
        f'{cache}/val_fr_to_hv.npy',
        f'{cache}/test_fr_to_hv.npy',
    ]
    ab_files = [
        f'{cache}/train_ab_counts.npy',
        f'{cache}/val_ab_counts_A.npy',
        f'{cache}/val_ab_counts_B.npy',
        f'{cache}/test_ab_counts_A.npy',
        f'{cache}/test_ab_counts_B.npy',
    ]
    f5w_files = [
        f'{cache}/val_f5w_4d_fr.npy',
        f'{cache}/val_f5w_old_fr.npy',
        f'{cache}/test_f5w_4d_fr.npy',
    ]
    classic_files = [f'{cache}/{tag}_classic41_hv.npy' for tag in ('train', 'val', 'val_k3', 'test', 'test_k3')]
    stages = [
        _stage(
            'fresh12:regime_prandom',
            'build_regime_prandom.py',
            [],
            [
                f'{C46A}/feat/train_stat27.npy',
                f'{C46A}/feat/train_prandom_clean.npy',
                f'{FRESH_DATA}/train/c_item_id.npy',
            ],
            [prandom_fixed],
            ['fresh12:stat27_plight', 'fresh:prep'],
            'LightGBM display-regime label for M < 50 train feeds (train_prandom_fixed_full)',
            root='zero_v3',
            env=zero_env,
        ),
        _stage(
            'fresh12:zero_ab_counts',
            'build_ab_counts.py',
            [],
            [
                f'{ARTIFACTS}/data/flat/train/cand_item_id.npy',
                f'{ARTIFACTS}/data/flat/val/cand_item_id.npy',
                f'{ARTIFACTS}/data/flat/test/cand_item_id.npy',
                f'{FRESH_DATA}/train/c_item_id.npy',
            ],
            [*row_maps, *ab_files],
            ['fresh12:flatten', 'fresh:prep'],
            'strictly causal A/B user-split ab_counts (24 cols, 23 kept) and ranker<->fresh row maps',
            root='zero_v3',
            env=zero_env,
        ),
        _stage(
            'fresh12:zero_f5w_4d',
            'build_f5w_4d.py',
            [],
            [f'{FRESH_DATA}/test/c_item_id.npy', f'{FRESH4_DATA}/feat/train_f5wt.npy'],
            f5w_files,
            ['fresh:prep', 'fresh:f5wt'],
            '4-day val/test f5w arrays clipped to train_f5wt maxima',
            root='zero_v3',
            env=zero_env,
        ),
        _stage(
            'fresh12:zero_classic41',
            'build_classic41.py',
            [],
            [
                *row_maps,
                f'{FRESH_DATA}/feat/train_cf.npy',
                f'{FRESH_DATA}/feat/train_covis2.npy',
                f'{FRESH_DATA}/feat/train_prev2t.npy',
                f'{FRESH7_DATA}/matching/multigap/train.npy',
                f'{C46A}/feat_k3/test_cf_k3.npy',
                f'{C46A}/feat_k3/test_covis2_k3.npy',
            ],
            classic_files,
            [
                'fresh12:zero_ab_counts',
                'fresh:cf_train',
                'fresh:covis2_test_train',
                'fresh:prev2t',
                'fresh:multigap',
                'fresh12:feat_k3',
            ],
            'classic41 (cf[16] + covis2[8] + prev2t[14] + multigap[3], 0% ist2c) in ranker order',
            root='zero_v3',
            env=zero_env,
        ),
    ]
    s1_needs = [
        prandom_fixed,
        *row_maps,
        *ab_files,
        *f5w_files,
        f'{FRESH4_DATA}/feat/train_f5wt.npy',
        f'{FRESH_DATA}/feat/val_clean_feed_mask.npy',
    ]
    s1_after = [
        'fresh12:regime_prandom',
        'fresh12:zero_ab_counts',
        'fresh12:zero_f5w_4d',
        'fresh:f5wt',
        'fresh:clean_mask',
    ]
    for member in cfg['members']:
        s1_name = member['name']
        s2_name = member['stage2']
        s1_ckpt = f'{ZERO_V3}/runs/{s1_name}/ema.pt'
        s2_ckpt = f'{ZERO_V3}/runs/{s2_name}/ema.pt'
        s2_k1 = f'{ZERO_V3}/runs/{s2_name}/val_ema_4d_k1_fr.npy'
        s2_test = f'{ZERO_V3}/runs/{s2_name}/test_ema_4d_fr.npy'
        stages.append(
            _stage(
                f'fresh12:zero_s1:{s1_name}',
                'train_zero_v3.py',
                _zero_v3_argv(member, common, 'stage1', None),
                s1_needs,
                [s1_ckpt],
                s1_after,
                f'Stage-1 zero-distillation {s1_name} ({member["arch"]}, seed {member["seed"]}, full train[:-100k])',
                device='gpu',
                root='zero_v3',
                env=zero_env,
            )
        )
        stages.append(
            _stage(
                f'fresh12:zero_s2:{s2_name}',
                'train_zero_v3.py',
                _zero_v3_argv(member, common, 'stage2_cfg', '{work}/' + s1_ckpt),
                [*s1_needs, s1_ckpt, *classic_files],
                [s2_ckpt, s2_k1, s2_test],
                [*s1_after, f'fresh12:zero_s1:{s1_name}', 'fresh12:zero_classic41'],
                f'Stage-2 days3 warm-start {s2_name} (+classic41, 0% ist, K=1 val + test inference)',
                device='gpu',
                root='zero_v3',
                env=zero_env,
            )
        )
    return stages
