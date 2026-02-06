ls inbox/
cat inbox/priya_sharma.txt
tail -f /var/log/lumi/errors.log
wc -l data/KL7042_adverse_events.csv
head -20 data/KL7042_adverse_events.csv
cat data/.lumi_cache.txt
grep "KL7042" data/.lumi_cache.txt
cat data/.export_incomplete_jan16.log
ls -lt data/ | head
tail -20 data/lumi_query_log.txt
cat .lumi_startup.log
grep -i "priya" slack_export_jan2026.txt
systemctl status lumi
cat .lumi_config.yaml | grep timeout
cd data
ls -la *.csv
cd ..
exit
