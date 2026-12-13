cd ~/avito_claude
ls runs/*/val_scores.npy | sed 's#runs/##;s#/val_scores.npy##' | tr '\n' ' '; echo
for R in night_s12000:1 night_s12000:2,f1_dcn_mlm_s31:1 night_s12000:2,f2_dcn_2ep_s32:1 night_s12000:2,u7_d384_l6_stats_dcn:1 night_s12000:2,u8_d384_l6_stats_dcn_mlm:1 night_s12000:3,f1_dcn_mlm_s31:1,f2_dcn_2ep_s32:1 night_s12000:1,f1_dcn_mlm_s31:1; do
  echo "$R $(nice -n 19 /opt/conda/bin/python blend.py --runs $R --no-future | grep val_all)"
done
echo VBLEND_DONE
