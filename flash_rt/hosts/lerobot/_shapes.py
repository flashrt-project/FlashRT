"""A native pipeline for other shapes than the ones written into its module.

Some native pipelines have the shape of the checkpoint they were written for as constants of their module: the number
of cameras, the rows of a chunk, the denoising steps. A policy fine-tuned on another robot has others.
:func:`with_constants` gives a copy of such a module with other values; the module itself, and what else uses it, stays
as it is.
"""

from __future__ import annotations

import ast
import importlib.util
import types


def with_constants(name: str, **constants) -> types.ModuleType:
    """The native module ``name`` run again with these values where it assigns or imports these names, so what it
    derives from them (other constants, default arguments) follows."""
    spec = importlib.util.find_spec(name)
    tree, left, body = ast.parse(spec.loader.get_source(name)), dict(constants), []
    for node in tree.body:
        body.append(node)
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if isinstance(target, ast.Name) and target.id in left:
            node.value = ast.copy_location(ast.Constant(left.pop(target.id)), node.value)
        for given in [alias.asname or alias.name for alias in node.names] if isinstance(node, ast.ImportFrom) else ():
            if given in left:
                body.append(ast.fix_missing_locations(ast.copy_location(
                    ast.Assign([ast.Name(given, ast.Store())], ast.Constant(left.pop(given))), node)))
    if left:
        raise RuntimeError(f"{name} does not assign {sorted(left)}")
    tree.body = body
    module = importlib.util.module_from_spec(spec)
    exec(compile(tree, spec.origin, "exec"), module.__dict__)
    return module
