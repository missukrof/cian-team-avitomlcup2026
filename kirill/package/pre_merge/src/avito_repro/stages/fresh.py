"""Stages of the fresh branch of the final submission, from raw data to the final blend.

Every script is a frozen copy from vendor/source_snapshot/fresh and runs in its own research
folder, <work>/fresh/<root>, as `python src/<script> ...`, exactly as on the pod. Arguments
of the networks are the args saved in their checkpoints (configs/fresh/nets.json).

Three steps had no saved script; avito_repro.stages.fresh_gaps reconstructs them (see the
module). The f5 correction and the leak model are run through source adapters that keep
only the part of the original script that trains and saves them.
"""

import json
from pathlib import Path

from . import fresh12
from .workdir import REPO

NETS = REPO / 'configs/fresh/nets.json'
SPLITS = ('train', 'val', 'test')
F1 = 'fresh/fresh_1113'
F2 = 'fresh/fresh2_1117'
F4 = 'fresh/fresh4_1118'
F5 = 'fresh/fresh5_1118'


def _stage(id, root, script, argv, needs, makes, after, note, device='cpu', **extra):
    return dict(
        id=id,
        device=device,
        source='fresh',
        root=root,
        script=script,
        argv=list(argv),
        needs=list(needs),
        makes=list(makes),
        after=list(after),
        note=note,
        **extra,
    )


def _gap(id, argv, needs, makes, after, note):
    return dict(
        id=id,
        device='cpu',
        module='avito_repro.stages.fresh_gaps',
        argv=[*argv, '{work}/' + F1 + '/data'],
        needs=list(needs),
        makes=list(makes),
        after=list(after),
        note=note,
    )


def data_stages():
    """Raw parquet -> flat arrays -> features (S01-S15 of the provenance report)."""
    d = F1 + '/data'
    arrays = [f'{d}/{s}/c_item_id.npy' for s in SPLITS]
    st = [
        _stage(
            'fresh:prep',
            'fresh_1113',
            'src/prep.py',
            ['val', 'test', 'train'],
            [],
            arrays + [f'{d}/test/ts.npy', f'{d}/train/ts.npy', f'{d}/test/feed_id.npy'],
            [],
            'raw impressions -> flat arrays per split (polars from pylib)',
        ),
        _gap(
            'fresh:hist_items',
            ['hist_items'],
            arrays,
            [f'{d}/hist_items_u.npy', f'{d}/hist_items_cnt.npy'],
            ['fresh:prep'],
            'RECONSTRUCTED: unique history item ids of all splits with counts',
        ),
        _stage(
            'fresh:i2v_prep',
            'fresh_1113',
            'src/i2v_prep.py',
            [],
            [f'{d}/hist_items_u.npy'],
            [f'{d}/i2v/vocab.npy'] + [f'{d}/i2v/{s}_tok.npy' for s in SPLITS],
            ['fresh:hist_items'],
            'history token corpus (items seen >= 3 times), candidates of the same user removed',
        ),
        _stage(
            'fresh:itemstats',
            'fresh_1113',
            'src/itemstats.py',
            [],
            arrays,
            [f'{d}/istat_rate.npy'],
            ['fresh:prep'],
            'item statistics; istat_rate is used by ist2 and ist2c',
        ),
        _stage(
            'fresh:covis2_val',
            'fresh_1113',
            'src/covis2.py',
            ['8', 'val'],
            [f'{d}/i2v/vocab.npy'],
            [f'{d}/feat/val_covis2.npy', f'{d}/i2v/post_ptr.npy'],
            ['fresh:i2v_prep'],
            'co-visitation features; the first call builds the posting lists',
        ),
        _stage(
            'fresh:covis2_test_train',
            'fresh_1113',
            'src/covis2.py',
            ['8', 'test,train'],
            [f'{d}/i2v/post_ptr.npy'],
            [f'{d}/feat/test_covis2.npy', f'{d}/feat/train_covis2.npy'],
            ['fresh:covis2_val'],
            'co-visitation features of test and train',
        ),
        _stage(
            'fresh:ist2',
            'fresh_1113',
            'src/ist2.py',
            [],
            [f'{d}/istat_rate.npy', f'{d}/i2v/vocab.npy'],
            [f'{d}/feat/{s}_ist2.npy' for s in SPLITS],
            ['fresh:itemstats', 'fresh:i2v_prep'],
            'item statistics per candidate (train leave-one-out)',
        ),
        _stage(
            'fresh:cf',
            'fresh_1113',
            'src/cf.py',
            [],
            arrays,
            [f'{d}/feat/val_cf.npy', f'{d}/feat/test_cf.npy'],
            ['fresh:prep'],
            'user-item collaborative features of val and test',
        ),
        _stage(
            'fresh:cf_train',
            'fresh_1113',
            'src/cf_train.py',
            ['8'],
            [f'{d}/hist_items_u.npy'],
            [f'{d}/feat/train_cf.npy'],
            ['fresh:hist_items', 'fresh:cf'],
            'collaborative features of train, 8 processes (about 80 min)',
        ),
        _stage(
            'fresh:f5w',
            'fresh_1113',
            'src/f5w.py',
            ['8'],
            arrays,
            [f'{d}/feat/{s}_f5w.npy' for s in SPLITS],
            ['fresh:prep'],
            'next/previous f5 of the same item; train in 31 random worlds (rng 123)',
        ),
        _stage(
            'fresh:prev2',
            'fresh_1113',
            'src/prev2.py',
            [],
            arrays,
            [f'{d}/feat/val_prev2.npy', f'{d}/feat/test_prev2.npy'],
            ['fresh:prep'],
            "features of the user's earlier feeds, val and test",
        ),
        _stage(
            'fresh:prev2_train',
            'fresh_1113',
            'src/prev2_train.py',
            ['3'],
            arrays,
            [f'{d}/feat/train_prev2.npy'],
            ['fresh:prep'],
            'the same for train',
        ),
        _gap(
            'fresh:prev2t',
            ['prev2t'],
            [f'{d}/feat/{s}_prev2.npy' for s in SPLITS],
            [f'{d}/feat/{s}_prev2t.npy' for s in SPLITS],
            ['fresh:prev2', 'fresh:prev2_train'],
            'RECONSTRUCTED: float16(sign(x) log1p|x|) of prev2; only full_x uses it',
        ),
        _stage(
            'fresh:ist2c',
            'fresh2_1117',
            'src/ist2c.py',
            [],
            [f'{d}/feat/train_ist2.npy', f'{d}/istat_rate.npy'],
            ['fresh/fresh2_1117/data/feat/train_ist2c.npy'],
            ['fresh:ist2'],
            'time-causal item statistics for train; val/test link to ist2',
        ),
        _stage(
            'fresh:f5wt',
            'fresh4_1118',
            'src/mk_f5wt.py',
            ['8', '4', 'f5wt'],
            arrays,
            [F4 + '/data/feat/train_f5wt.npy'],
            ['fresh:prep', 'fresh:f5w'],
            'train f5 features in 122 test-like worlds (rng 777)',
        ),
        _stage(
            'fresh:hpop',
            'fresh5_1118',
            'src/mk_hpop.py',
            [],
            [f'{d}/i2v/post_ptr.npy'],
            [F5 + f'/data/feat/{s}_hpop.npy' for s in SPLITS],
            ['fresh:covis2_val'],
            'history popularity bucket (full5_a, full5_b)',
        ),
        _stage(
            'fresh:feat_val',
            'fresh_1113',
            'src/feat.py',
            ['val', 'val_v1'],
            arrays,
            [f'{d}/feat/val_v1_X.npy', f'{d}/feat/val_v1_names.json'],
            ['fresh:prep'],
            '98 handcrafted features (GPU), val',
            device='gpu',
        ),
        _stage(
            'fresh:feat_test',
            'fresh_1113',
            'src/feat.py',
            ['test', 'test_v1'],
            arrays,
            [f'{d}/feat/test_v1_X.npy', f'{d}/feat/test_v1_K.npy'],
            ['fresh:prep'],
            'the same, test',
            device='gpu',
        ),
        _stage(
            'fresh:feat_tr400',
            'fresh_1113',
            'src/feat.py',
            ['train', 'tr400_v1', '400000', '0'],
            arrays,
            [f'{d}/feat/tr400_v1_X.npy', f'{d}/feat/tr400_v1_K.npy'],
            ['fresh:prep'],
            'the same, 400 000 train feeds (rng 0)',
            device='gpu',
        ),
        _gap(
            'fresh:tr400_sel',
            ['tr400_sel'],
            [f'{d}/train/c_item_id.npy'],
            [f'{d}/feat/tr400_sel.npy'],
            ['fresh:prep'],
            'the 400 000 train feeds of feat.py (sorted default_rng(0) choice)',
        ),
    ]
    for split in SPLITS:
        argv = [split] + (['data/feat/tr400_sel.npy'] if split == 'train' else [])
        st.append(
            _stage(
                f'fresh:leak_{split}',
                'fresh_1113',
                'src/leak.py',
                argv,
                arrays + ([f'{d}/feat/tr400_sel.npy'] if split == 'train' else []),
                [f'{d}/leak/{split}_X.npy', f'{d}/leak/{split}_hasf.npy'],
                ['fresh:prep'] + (['fresh:tr400_sel'] if split == 'train' else []),
                'links of a feed to later feeds of the same user or item sequence',
            )
        )
    return st


def _feature_needs(net):
    """Feature files a network reads, by the lookup rules of its trainer."""
    a = net['args']
    d = F1 + '/data/feat'
    names = []
    if a.get('cf'):
        names.append('cf')
    for key in ('xf', 'xfr'):
        names += [x for x in a.get(key, '').split(',') if x]
    files, after = [], set()
    producer = {
        'cf': 'fresh:cf_train',
        'covis2': 'fresh:covis2_test_train',
        'ist2': 'fresh:ist2',
        'ist2c': 'fresh:ist2c',
        'f5w': 'fresh:f5w',
        'prev2t': 'fresh:prev2t',
    }
    for x in names:
        if x == 'ist2c':
            files.append('fresh/fresh2_1117/data/feat/train_ist2c.npy')
        else:
            files += [f'{d}/{s}_{x}.npy' for s in SPLITS]
        after.add(producer[x])
        if x == 'f5w' and net['env'].get('FMAP'):
            files.append(F4 + '/data/feat/train_f5wt.npy')
            after.add('fresh:f5wt')
    if a.get('hpop'):
        files.append(F5 + '/data/feat/train_hpop.npy')
        after.add('fresh:hpop')
    return files, sorted(after)


def argv_of(args, work_root='{work}/' + F1):
    out = []
    for key, value in args.items():
        if value is True:
            out.append('--' + key)
        elif value is False or value is None:
            continue
        elif key == 'init':
            out += ['--init', value.replace('work/fresh_1113', work_root)]
        else:
            out += ['--' + key, str(value)]
    return out


def net_stages(nets):
    stages = []
    for run, net in nets.items():
        files, after = _feature_needs(net)
        needs = files + [F1 + '/data/train/c_item_id.npy']
        if net['init']:
            parent = net['init']['run']
            needs.append(f'{F1}/runs/{parent}/{net["init"]["checkpoint"]}')
            after.append('fresh:train:' + parent)
        root_dir = 'fresh/' + net['root']
        makes = [f'{root_dir}/runs/{run}/{c}' for c in sorted(net['checkpoints'])]
        makes += [f'{root_dir}/runs/{run}/test_pred_{t}.npy' for t in net['final_tags']]
        recipe = net['recipe']
        stages.append(
            _stage(
                'fresh:train:' + run,
                net['root'],
                net['script'],
                argv_of(net['args']),
                needs,
                makes,
                ['fresh:prep', *after],
                f'network ({recipe})'
                + (f', init {net["init"]["run"]}/{net["init"]["checkpoint"]}' if net['init'] else '')
                + (f'; in the final with weight {net["final_weight"]}' if net['final_weight'] else ''),
                device='gpu',
                env=dict(net['env']),
            )
        )
    return stages


def model_stages(world_f5=True):
    """full_c on the train sample, the f5 correction of c10 (world_f5) and the leak model."""
    d = F1 + '/data'
    stages = [
        _stage(
            'fresh:pred_train_full_c',
            'fresh_1113',
            'src/pred_train.py',
            ['full_c', 'data/feat/tr400_sel.npy', 'data/feat/tr400_nn_full_c.npy'],
            [f'{F1}/runs/full_c/best.pt', f'{d}/feat/tr400_sel.npy'],
            [f'{d}/feat/tr400_nn_full_c.npy'],
            ['fresh:train:full_c', 'fresh:tr400_sel'],
            'scores of full_c on the 400 000 train feeds: the base of the f5 correction',
            device='gpu',
        ),
    ]
    if world_f5:
        stages.append(
            _stage(
                'fresh:f5corr_model',
                'fresh_1113',
                'src/f5corr.py',
                ['none', 'none', '1.0'],
                [
                    f'{d}/feat/tr400_nn_full_c.npy',
                    f'{d}/feat/tr400_v1_X.npy',
                    f'{d}/feat/val_v1_names.json',
                    f'{d}/train/ts.npy',
                ],
                [f'{d}/f5corr_model.txt'],
                ['fresh:pred_train_full_c', 'fresh:feat_tr400', 'fresh:feat_val'],
                'LightGBM f5 correction on 4 train worlds (rng 7), 300 trees',
                adapter='f5corr_model',
                env={'THREADS': '10'},
            )
        )
    stages.append(
        _stage(
            'fresh:leak_model',
            'fresh2_1117',
            'src/assemble_f2.py',
            [],
            [
                f'{d}/leak/train_X.npy',
                f'{d}/leak/test_X.npy',
                f'{d}/feat/tr400_v1_X.npy',
                f'{d}/feat/test_v1_X.npy',
            ],
            [f'{d}/leak/test_zml.npy'],
            [
                'fresh:leak_train',
                'fresh:leak_test',
                'fresh:feat_tr400',
                'fresh:feat_test',
            ],
            'LightGBM on train feeds with a known future; its per-feed z-score on test (zml)',
            adapter='leak_model',
            env={'THREADS': '12'},
        )
    )
    return stages


def final_stage(config_path, anchor_name, nets, future_name=None):
    """The final blend: anchor mix, my part, f5 correction, networks and student pools."""
    cfg = json.loads(Path(config_path).read_text())
    heads = sorted(set(cfg['heads']))
    needs = []
    for entry in heads:
        run, tag = entry.split(':')
        needs.append(f'fresh/{nets[run]["root"]}/runs/{run}/test_pred_{tag}.npy')
    after = sorted({'fresh:train:' + h.split(':')[0] for h in heads})
    for network in network_heads(cfg):
        net = NETWORKS[network]
        needs.append(f'fresh/{net["root"]}/{net["prediction"]}')
        after.append('fresh:net:' + network)
    d = F1 + '/data'
    needs += [f'{d}/leak/test_zml.npy', f'{d}/leak/test_hasf.npy']
    after += ['fresh:leak_model', 'fresh:leak_test']
    pure = cfg.get('f5corr_models', [])
    if pure:
        needs += [f'fresh12/agy/{model}' for model in pure]
        after += ['fresh12:f5corr_pure', 'fresh12:f5corr_pure5w']
    else:
        needs.append(f'{d}/f5corr_model.txt')
        after.append('fresh:f5corr_model')
    for pool in cfg.get('pools', []):
        if 'scores' in pool:
            needs.append(f'{fresh12.SCORES}/{pool["scores"]}')
            after.append('fresh12:g13:' + pool['scores'].removeprefix('fk3_').removesuffix('_test.parquet'))
            continue
        needs.append(f'{fresh12.ARTIFACTS}/data/flat/test/feeds.parquet')
        for member in pool['members']:
            needs.append(f'{fresh12.SYNC}/runs/predictions/nn_{member}_{pool["tag"]}_test.npy')
            after.append('fresh12:ft_sync:' + member)
    if cfg.get('cadg_pool'):
        for member in cfg['cadg_pool']['members']:
            needs.append(f'{fresh12.C46A}/runs/{member["file"]}')
            after.append('fresh12:c46a_infer_k3:' + member['name'])
    if cfg.get('convex_blend'):
        fname = cfg['convex_blend'].get('file', 'test_ema_4d_fr.npy')
        for member in cfg['convex_blend']['members']:
            needs.append(f'{fresh12.ZERO_V3}/runs/{member}/{fname}')
            after.append('fresh12:zero_s2:' + member)
    anchors = [
        '--anchor',
        f'{{work}}/project/research_claude/subs/{anchor_name}.parquet',
    ]
    for name in [anchor_name] + ([future_name] if future_name else []):
        needs.append(f'project/research_claude/subs/{name}.parquet')
        after.append('mix:' + name)
    if future_name:
        anchors += [
            '--future-anchor',
            f'{{work}}/project/research_claude/subs/{future_name}.parquet',
        ]
    stage = dict(
        id='final:' + cfg['name'],
        device='cpu',
        module='avito_repro.final',
        argv=[
            'build',
            '--layout',
            '{work}/final_layout.json',
            '--config',
            str(Path(config_path).resolve()),
            '--out',
            '{work}/final',
            '--override',
            'zml',
            *anchors,
            '--skip-input-check',
            '--no-reference',
        ],
        needs=needs,
        makes=[f'final/{cfg["name"]}.parquet'],
        after=after,
        note='anchor A + my part (z-mean of heads), leak override, f5 correction'
        + (', networks' if cfg.get('networks') else '')
        + (', pools of ranker students' if cfg.get('pools') else '')
        + (', c46a K=3 pool' if cfg.get('cadg_pool') else '')
        + (', WarmC_p9_v33 convex blend' if cfg.get('convex_blend') else ''),
    )
    if pure:
        # build_super_feats of the f5 models is compiled by numba of the ranker environment.
        stage['python'] = fresh12.PYTHON
        stage['env'] = {'POLARS_MAX_THREADS': '4'}
    return stage


MATCHING_ENV = {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}
FAMILY_C_ENV = {
    'TZ': 'Europe/Moscow',
    'OPENBLAS_NUM_THREADS': '1',
    'OMP_NUM_THREADS': '2',
    'MKL_NUM_THREADS': '2',
    'NUMEXPR_NUM_THREADS': '2',
    'CUDA_VISIBLE_DEVICES': '0',
}
# The three independent networks of c10 and c36, by the head name of the final manifests.
NETWORKS = {
    'h702_match2': dict(
        root='fresh7_1120',
        script='src/matching/train.py',
        argv=['full2', 'retrieval', 'deep'],
        prediction='runs/h702_match2/test_pred_ema.npy',
        env=MATCHING_ENV,
    ),
    'h811_full/final': dict(
        root='fresh9_1122',
        script='src/match3/train.py',
        argv=['h811_full'],
        prediction='runs/h811_full/final/test_pred_ema.npy',
        env=FAMILY_C_ENV,
    ),
    'd0_ctrl': dict(
        root='fresh10_1123',
        script='src/match3/train.py',
        argv=['d0_ctrl'],
        prediction='runs/d0_ctrl/test_pred_ema.npy',
        env=FAMILY_C_ENV,
    ),
}


def network_stages(heads: list[str]) -> list[dict]:
    """The val mask of the ev5 metric, the causal item statistics and the networks of `heads`
    (names of NETWORKS). Each network is trained from scratch on the flat arrays, the raw item
    embeddings and the statistics; it writes its val and test predictions at the end."""
    data = F1 + '/data'
    arrays = [f'{data}/{s}/c_item_id.npy' for s in SPLITS]
    mask = f'{data}/feat/val_clean_feed_mask.npy'
    statistics = [f'fresh/fresh7_1120/data/matching/{s}.npy' for s in SPLITS]
    stages = [
        _gap(
            'fresh:clean_mask',
            ['clean_mask'],
            arrays,
            [mask],
            ['fresh:prep'],
            'RECONSTRUCTED: val feeds without a link to a later feed (leak.py links)',
        ),
        _stage(
            'fresh:causal',
            'fresh7_1120',
            'src/matching/causal.py',
            [],
            arrays,
            statistics,
            ['fresh:prep'],
            'item views, CTR and exposure from train feeds at least 3 days older',
        ),
    ]
    for head in heads:
        net = NETWORKS[head]
        stages.append(
            _stage(
                'fresh:net:' + head,
                net['root'],
                net['script'],
                net['argv'],
                [*statistics, mask],
                [f'fresh/{net["root"]}/{net["prediction"]}'],
                ['fresh:causal', 'fresh:clean_mask'],
                f'independent network {head}, 169 308 steps, seed in its recipe',
                device='gpu',
                env=dict(net['env']),
            )
        )
    return stages


def load_nets():
    return json.loads(NETS.read_text())['nets']


def needed_nets(config_path, nets):
    """The heads of a final config, their parents, and full_c (base of the f5 model)."""
    cfg = json.loads(Path(config_path).read_text())
    want = {h.split(':')[0] for h in cfg['heads']} | {'full_c'}
    for run in list(want):
        if nets[run]['init']:
            want.add(nets[run]['init']['run'])
    order = sorted(want, key=lambda r: (nets[r]['init'] is not None, nets[r]['root'], r))
    return {r: nets[r] for r in order}


def network_heads(cfg):
    """Names of the independent networks of a final config (NETWORKS keys)."""
    heads = [h for network in cfg.get('networks', []) for h in network['heads']]
    return sorted({h.split(':')[0] for h in heads})


def build(config_path, anchor_name, future_name=None):
    cfg = json.loads(Path(config_path).read_text())
    nets = needed_nets(config_path, load_nets())
    pure = bool(cfg.get('f5corr_models'))
    stages = [*data_stages(), *net_stages(nets), *model_stages(world_f5=not pure)]
    networks = network_heads(cfg)
    if networks:
        stages += network_stages(networks)
    if cfg.get('cadg_pool') or cfg.get('convex_blend'):
        fresh_dir = F1 + '/data'
        stages.append(
            _stage(
                'fresh:multigap',
                'fresh7_1120',
                'src/matching/causal.py',
                ['multigap'],
                [f'{fresh_dir}/{s}/c_item_id.npy' for s in SPLITS],
                [f'fresh/fresh7_1120/data/matching/multigap/{s}.npy' for s in SPLITS],
                ['fresh:prep'],
                'multi-gap (3/5/7/10d) causal item statistics for c46a and WarmC_p9_v33',
            )
        )
    if pure or cfg.get('pools') or cfg.get('cadg_pool') or cfg.get('convex_blend'):
        stages += fresh12.build()
    if cfg.get('cadg_pool'):
        stages += fresh12.c46a_stages()
    if cfg.get('convex_blend'):
        stages += fresh12.zero_v3_stages()
    stages.append(final_stage(config_path, anchor_name, nets, future_name))
    return stages
