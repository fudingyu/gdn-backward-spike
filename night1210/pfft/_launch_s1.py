# Launch the S1-PROG chain on the 1660 Ti via win1660.bg (WMI Create, survives the SSH session).
import sys, os
sys.path.insert(0, r"C:\MyData\Development\ZCode\harp-llm\vps")
import win1660
script = r"powershell -NoProfile -ExecutionPolicy Bypass -File D:\pfft\_run_s1prog.ps1"
rc, out, err = win1660.bg(script, r"D:\pfft\s1prog.log", r"D:\pfft\s1prog.err")
print("RC", rc, out, err)
