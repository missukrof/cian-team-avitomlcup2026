cd work/fresh4_1118
xargs -P 3 -d "\n" -I{} bash -c "{}" < src/camp_t.txt
echo campaign t done
