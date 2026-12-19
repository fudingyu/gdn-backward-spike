# Detached launcher: survives the PTY session ending (per project memory, `setsid nohup bash`
# gets killed when the pywinpty session closes; Popen with start_new_session survived before).
import subprocess, sys
log = open('/root/pfft/chain.log', 'ab')
p = subprocess.Popen(['bash', '/root/pfft/_run_pfft.sh'], stdin=subprocess.DEVNULL,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd='/root/pfft')
print('LAUNCHED pid', p.pid)
