"""Live process identities and a single-controller lock, without os.kill on Windows."""
import contextlib
import ctypes
from ctypes import wintypes
import os
from pathlib import Path


def process_token(pid):
    pid=int(pid)
    if pid<=0: return None
    if os.name!='nt':
        try:
            stat=Path(f'/proc/{pid}/stat').read_text(encoding='utf-8').rsplit(')',1)[1].split()
            if stat[0]=='Z': return None
            return {'pid':pid,'created':stat[19]}
        except FileNotFoundError:
            return None
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        error=ctypes.get_last_error()
        if error==87: return None  # PID does not exist, rather than an observation timeout.
        raise OSError(error,'Unable to verify process identity; not treating it as stopped')
    try:
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value!=259: return None
        times=[wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle,*[ctypes.byref(t) for t in times]):
            raise ctypes.WinError(ctypes.get_last_error())
        created=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
        return {'pid':pid,'created':created}
    finally:
        kernel.CloseHandle(handle)


def same_live_process(token):
    return bool(token and process_token(token['pid'])==token)


@contextlib.contextmanager
def controller_lock(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        if path.stat().st_size==0: stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt': msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(stream,fcntl.LOCK_UN)


@contextlib.contextmanager
def keep_system_awake():
    # Temporary execution request, released when this controller exits. The screen
    # may turn off; no permanent Windows power-plan setting is modified.
    kernel=None
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.SetThreadExecutionState.argtypes=[wintypes.DWORD]
        kernel.SetThreadExecutionState.restype=wintypes.DWORD
        if not kernel.SetThreadExecutionState(0x80000001):
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if kernel: kernel.SetThreadExecutionState(0x80000000)
