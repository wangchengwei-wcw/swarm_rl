import sys, os as _os, importlib as _importlib, importlib.util as _util

# 确保项目根目录在 sys.path 最前面
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

def _pin_package(name, pkg_dir):
    """强制把项目本地包锁定到 sys.modules，防止被 Isaac Sim 路径里的同名包覆盖。"""
    init = _os.path.join(pkg_dir, "__init__.py")
    if not _os.path.exists(init):
        return
    for k in list(sys.modules.keys()):
        if k == name or k.startswith(name + "."):
            del sys.modules[k]
    spec = _util.spec_from_file_location(name, init, submodule_search_locations=[pkg_dir])
    mod = _importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

# 锁定所有与 Isaac Sim 内部路径有命名冲突的项目包
for _pkg in ("utils", "config"):
    _pin_package(_pkg, _os.path.join(_project_root, _pkg))
