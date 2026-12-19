# Queue the ablation chain behind the P-FFT arms: as soon as P-FFT-trace.json is written,
# stop the main chain (it would otherwise spend ~20 min on the S1 small-model arms, now deferred)
# and start the A1/A2 ablations detached.
import json, os, subprocess, time
while not os.path.exists('/root/pfft/out/P-FFT-trace.json'):
    time.sleep(15)
time.sleep(5)
subprocess.run(['pkill', '-f', 'pfft.py --out out'], capture_output=True)
subprocess.run(['pkill', '-f', '_run_pfft.sh'], capture_output=True)
time.sleep(5)
log = open('/root/pfft/chain_abl.log', 'ab')
p = subprocess.Popen(['bash', '/root/pfft/_run_abl.sh'], stdin=subprocess.DEVNULL,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd='/root/pfft')
print('ABL_LAUNCHED pid', p.pid)
