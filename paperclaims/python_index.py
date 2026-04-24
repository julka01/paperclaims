from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Union

from .artifact_bundle import ArtifactBundle
from .models import ClassHit, Evidence, ValueHit


@dataclass
class ModuleInfo:
    path: Path
    rel_path: str
    text: str
    lines: List[str]
    tree: Optional[ast.AST]


def _literal_value(node: ast.AST) -> object:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


class WorkspaceIndex:
    def __init__(self, root: Union[str, Path, ArtifactBundle]):
        if isinstance(root, ArtifactBundle):
            self.bundle = root
            self.root = root.root
        else:
            self.bundle = ArtifactBundle(root)
            self.root = self.bundle.root
        self.modules: List[ModuleInfo] = []
        self._load_modules()

    def _load_modules(self) -> None:
        for path in self.bundle.python_files(ignore_scope=True):
            text = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError:
                tree = None
            self.modules.append(
                ModuleInfo(
                    path=path.resolve(),
                    rel_path=str(path.resolve().relative_to(self.root)),
                    text=text,
                    lines=text.splitlines(),
                    tree=tree,
                )
            )

    def resolve_files(self, files: Optional[Iterable[Union[str, Path]]]) -> List[ModuleInfo]:
        if not files:
            return self.modules

        resolved: set[Path] = set()
        for item in files:
            item_path = Path(item)
            if not item_path.is_absolute():
                item_path = (self.root / item_path).resolve()
            resolved.add(item_path)
        return [module for module in self.modules if module.path in resolved]

    def find_lines(
        self,
        pattern: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
        regex: bool = False,
        flags: int = 0,
        limit: int = 10,
    ) -> List[Evidence]:
        hits: List[Evidence] = []
        modules = self.resolve_files(files)
        compiled = re.compile(pattern, flags) if regex else None

        for module in modules:
            for line_no, line in enumerate(module.lines, start=1):
                matched = compiled.search(line) if compiled else pattern in line
                if matched:
                    hits.append(
                        Evidence(
                            path=module.path,
                            line=line_no,
                            snippet=line.strip(),
                        )
                    )
                    if len(hits) >= limit:
                        return hits
        return hits

    def find_classes(
        self,
        class_name: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
    ) -> List[ClassHit]:
        hits: List[ClassHit] = []
        for module in self.resolve_files(files):
            if module.tree is None:
                continue
            for node in ast.walk(module.tree):
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    bases = tuple(ast.unparse(base) for base in node.bases)
                    snippet = module.lines[node.lineno - 1].strip()
                    hits.append(
                        ClassHit(
                            path=module.path,
                            line=node.lineno,
                            bases=bases,
                            snippet=snippet,
                        )
                    )
        return hits

    def find_assignments(
        self,
        name: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
    ) -> List[ValueHit]:
        hits: List[ValueHit] = []
        for module in self.resolve_files(files):
            if module.tree is None:
                continue
            for node in ast.walk(module.tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            hits.append(
                                ValueHit(
                                    path=module.path,
                                    line=node.lineno,
                                    value=_literal_value(node.value),
                                    snippet=module.lines[node.lineno - 1].strip(),
                                )
                            )
                elif isinstance(node, ast.AnnAssign):
                    target = node.target
                    if isinstance(target, ast.Name) and target.id == name:
                        hits.append(
                            ValueHit(
                                path=module.path,
                                line=node.lineno,
                                value=_literal_value(node.value) if node.value is not None else None,
                                snippet=module.lines[node.lineno - 1].strip(),
                            )
                        )
        return hits

    def find_argument_defaults(
        self,
        flag: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
    ) -> List[ValueHit]:
        hits: List[ValueHit] = []
        for module in self.resolve_files(files):
            if module.tree is None:
                continue
            for node in ast.walk(module.tree):
                if not isinstance(node, ast.Call):
                    continue
                if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
                    continue

                option_strings = []
                for arg in node.args:
                    value = _literal_value(arg)
                    if isinstance(value, str):
                        option_strings.append(value)

                if flag not in option_strings:
                    continue

                default_value = None
                for keyword in node.keywords:
                    if keyword.arg == "default":
                        default_value = _literal_value(keyword.value)
                        break

                hits.append(
                    ValueHit(
                        path=module.path,
                        line=node.lineno,
                        value=default_value,
                        snippet=module.lines[node.lineno - 1].strip(),
                    )
                )
        return hits

    def find_parameter_defaults(
        self,
        param_name: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
    ) -> List[ValueHit]:
        hits: List[ValueHit] = []
        for module in self.resolve_files(files):
            if module.tree is None:
                continue
            for node in ast.walk(module.tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue

                positional = list(node.args.posonlyargs) + list(node.args.args)
                positional_defaults = [None] * (len(positional) - len(node.args.defaults))
                positional_defaults.extend(node.args.defaults)

                for arg_node, default_node in zip(positional, positional_defaults):
                    if arg_node.arg != param_name or default_node is None:
                        continue
                    hits.append(
                        ValueHit(
                            path=module.path,
                            line=default_node.lineno,
                            value=_literal_value(default_node),
                            snippet=module.lines[default_node.lineno - 1].strip(),
                        )
                    )

                for arg_node, default_node in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if arg_node.arg != param_name or default_node is None:
                        continue
                    hits.append(
                        ValueHit(
                            path=module.path,
                            line=default_node.lineno,
                            value=_literal_value(default_node),
                            snippet=module.lines[default_node.lineno - 1].strip(),
                        )
                    )
        return hits
