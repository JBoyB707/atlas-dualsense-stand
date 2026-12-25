"""Run our own background Blender, below normal priority, 2 threads; stop ONLY that child if free memory gets low. bl.py script.py args..."""
import subprocess, sys, time, ctypes
class M(ctypes.Structure): _fields_=[("l",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in "tp ap tf af tv av ae".split()]
def free(): m=M(); m.l=ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap>>20
B=r"D:\Blender\blender-5.3.1-windows-x64\blender.exe"; print("free MB before",free(),flush=True)
p=subprocess.Popen([B,"--background","--factory-startup","-t","2","--python-exit-code","3","-P",sys.argv[1],"--"]+sys.argv[2:],creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS); lo=9e9
while p.poll() is None:
    f=free(); lo=min(lo,f)
    if f<450: print("LOW MEMORY, stopping own blender",p.pid,f,flush=True); p.kill(); break
    time.sleep(1)
print("exit",p.wait(),"lowest free MB",lo,flush=True)
