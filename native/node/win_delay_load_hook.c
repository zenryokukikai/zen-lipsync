// Windows only (build-win.mjs): the addon's N-API imports are linked against node.exe and delay-loaded
// (/DELAYLOAD:node.exe). When the delay-load helper is about to load "node.exe", this hook hands it the module of the
// running process instead, so the addon binds to the host that loaded it even when that host is not named node.exe
// (a single executable application, Electron). The same hook node-gyp links into addons (its win_delay_load_hook.cc).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <delayimp.h>
#include <string.h>

static FARPROC WINAPI zl_delay_load_hook(unsigned event, DelayLoadInfo *info) {
  if (event != dliNotePreLoadLibrary) return NULL;
  if (_stricmp(info->szDll, "node.exe") != 0) return NULL;
  return (FARPROC)GetModuleHandleW(NULL);
}

const PfnDliHook __pfnDliNotifyHook2 = zl_delay_load_hook;
#endif
