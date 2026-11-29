"""Verify the proposed wrapper dispatch and the false constexpr branch on CPU."""
import argparse
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import struct


def kernel(source):
    tree = ast.parse(source)
    return next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "kernel_unified_attention")


class FoldFalseAccumulator(ast.NodeTransformer):
    def visit_If(self, node):
        self.generic_visit(node)
        if isinstance(node.test, ast.Name) and node.test.id == "PV_ACCUMULATE":
            assert ast.unparse(node.body[0]) == "acc = tl.dot(P.to(V.dtype), V, acc=acc)"
            return node.orelse
        return node


def f32(value):
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("proposal", type=Path)
    args = parser.parse_args()
    source = args.baseline.read_bytes()
    changed = args.proposal.read_bytes()
    sha = lambda data: hashlib.sha256(data).hexdigest()
    assert sha(source) == "5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf"
    assert sha(changed) == "591e23ce7516a3f4a64bd1520d41f894256eeed359f418e57008aa0745274189"
    target = kernel(changed)
    assert target.args.args[-1].arg == "PV_ACCUMULATE"
    assert ast.literal_eval(target.args.defaults[-1]) is False
    target.args.args.pop()
    target.args.defaults.pop()
    fallback = FoldFalseAccumulator().visit(target)
    assert ast.dump(fallback) == ast.dump(kernel(source))

    corpus = Path(__file__).resolve().parents[1] / "micro-blockm32-q2048/independent-cpu/compare_wrappers.py"
    checker = runpy.run_path(str(corpus))
    previous, _ = checker["wrapper"](args.baseline)
    proposed, _ = checker["wrapper"](args.proposal)
    rows = []
    for case, inputs, _, narrow_on in checker["inputs"]():
        original_calls = previous(inputs)
        changed_calls = proposed(inputs)
        for (op, grid, kwargs), (new_op, new_grid, new_kwargs) in zip(original_calls, changed_calls, strict=True):
            assert (op, grid) == (new_op, new_grid), case
            if op == "kernel_unified_attention":
                assert new_kwargs.pop("PV_ACCUMULATE") == narrow_on, case
            assert new_kwargs == kwargs, case
        rows.append(dict(case=case, flag=narrow_on, grid=list(original_calls[0][1])))
    assert len(rows) == 38 and sum(r["flag"] for r in rows) == 7
    old_acc = 1 + Fraction(1, 2**23)
    alpha = 1 - Fraction(1, 2**24)
    old = f32(old_acc * alpha - 1)
    new = f32(Fraction(f32(old_acc * alpha)) - 1)
    assert old != new and new == 0.0
    print(json.dumps(dict(baseline_sha256=sha(source), proposal_sha256=sha(changed),
                          zero_flag_kernel_ast_sha256=sha(ast.dump(fallback).encode()),
                          captured_cases=rows,
                          scope="Real Python wrappers, captured Triton launch on CPU. False constexpr folded in the Python AST. Proposal has no GPU measurement.",
                          fp32_rounding_counterexample=dict(old_acc="1+2^-23", alpha="1-2^-24",
                                                           P_bf16=1, V_bf16=-1, old_fused_multiply_add=old,
                                                           rounded_old_acc_times_alpha_then_PV=new)), indent=2))


if __name__ == "__main__":
    main()
