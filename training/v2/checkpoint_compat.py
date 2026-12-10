"""Restore Torch's real checkpoint-plan validation after ms-swift's legacy patch.

The reference workaround returned [] unconditionally. Here we restore the actual
installed Torch function, retaining its validation and the version-correct return.
"""
import ast
from pathlib import Path


def apply():
    from torch.distributed.checkpoint import default_planner
    path=Path(default_planner.__file__)
    tree=ast.parse(path.read_text())
    definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_validate_global_plan')
    namespace=dict(vars(default_planner))
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(path),'exec'),namespace)
    default_planner._validate_global_plan=namespace['_validate_global_plan']


apply()
