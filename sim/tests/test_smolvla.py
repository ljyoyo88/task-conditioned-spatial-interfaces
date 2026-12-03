"""Static checks of the as-executed SmolVLA packages (they need LeRobot and a CUDA GPU to run).

* every module parses and every internal ``from ... import name`` resolves to a definition;
* when LeRobot is installed, every module also imports.
"""
import ast
import importlib
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'rank1_controlled'
SMOLVLA = sorted((PACKAGE/'smolvla').rglob('*.py'))


def module_parts(path):
    parts = list(path.relative_to(ROOT).with_suffix('').parts)
    return parts[:-1] if parts[-1] == '__init__' else parts


def module_file(parts):
    base = ROOT.joinpath(*parts)
    for candidate in (base.with_suffix('.py'), base/'__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def top_level_names(path):
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split('.')[0] for a in node.names}
    return names


class SmolVLAStaticTests(unittest.TestCase):
    def test_internal_imports_resolve(self):
        self.assertGreater(len(SMOLVLA), 40)
        problems = []
        for path in SMOLVLA:
            me = module_parts(path)
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                base = me if path.name == '__init__.py' else me[:-1]
                target = base[:len(base)-(node.level-1)] + (node.module.split('.') if node.module else [])
                target_file = module_file(target)
                if target_file is None:
                    problems.append(f'{path.relative_to(ROOT)}: missing module {".".join(target)}')
                    continue
                for alias in node.names:
                    if alias.name not in top_level_names(target_file) and module_file(target+[alias.name]) is None:
                        problems.append(f'{path.relative_to(ROOT)}: {".".join(target)} has no {alias.name}')
        self.assertEqual(problems, [])

    def test_package_relative_files_exist(self):
        for arm in ('sg_positive', 's_only', 'sgshuffle', 'sg_probe'):
            self.assertTrue((PACKAGE/'smolvla'/arm/'config.json').is_file(), arm)
        self.assertTrue((PACKAGE/'smolvla/sg_probe/runtime-lock.json').is_file())

    @unittest.skipUnless(importlib.util.find_spec('lerobot') is not None, 'LeRobot not installed')
    def test_modules_import(self):
        for path in SMOLVLA:
            importlib.import_module('.'.join(module_parts(path)))


if __name__ == '__main__':
    unittest.main()
