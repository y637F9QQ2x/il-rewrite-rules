from __future__ import annotations

import copy
import enum
import pickle

import pytest

from il_rewrite.core.errors import ExprError
from il_rewrite.core.expr import (
    BINARY_OPS,
    COMMUTATIVE_OPS,
    COMPARISON_OPS,
    EXTEND_OPS,
    OP_INFO,
    SHIFT_OPS,
    UNARY_OPS,
    BinOp,
    Call,
    Const,
    Expr,
    Load,
    Op,
    Opaque,
    Phi,
    Store,
    UnaryOp,
    Var,
    iter_nodes,
    mask,
    node_count,
    to_signed,
    to_unsigned,
)
from il_rewrite.core.limits import MAX_CALL_ARGS, MAX_DEPTH, MAX_LOAD_SIZE, MAX_NAME_LENGTH, MAX_NODES, MAX_PHI_SOURCES, MAX_WIDTH
from il_rewrite.core.pattern import WildExpr


def chain(depth: int) -> Expr:
    node: Expr = Var("x")
    for _ in range(depth - 1):
        node = UnaryOp(Op.NOT, node)
    return node


a, b, c = Var("a"), Var("b"), Var("c")


class TestOps:
    def test_spec_names_exist(self):
        for name in ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "NOT", "NEG", "LSL", "LSR", "ASR",
                     "ROL", "ROR", "CMPE", "CMPNE", "CMPL", "CMPLE"]:
            assert isinstance(getattr(Op, name), Op)

    def test_aliases(self):
        assert Op.DIV is Op.DIVU
        assert Op.MOD is Op.MODU
        assert Op.CMPL is Op.CMPSLT
        assert Op.CMPLE is Op.CMPSLE

    def test_every_op_described(self):
        assert set(Op) == set(OP_INFO)
        assert BINARY_OPS | UNARY_OPS == set(Op)
        assert not BINARY_OPS & UNARY_OPS

    def test_categories(self):
        assert COMMUTATIVE_OPS == {Op.ADD, Op.MUL, Op.AND, Op.OR, Op.XOR, Op.CMPE, Op.CMPNE}
        assert SHIFT_OPS == {Op.LSL, Op.LSR, Op.ASR, Op.ROL, Op.ROR}
        assert EXTEND_OPS == {Op.SX, Op.ZX, Op.LOW_PART}
        assert len(COMPARISON_OPS) == 10

    def test_repr(self):
        assert repr(Op.ADD) == "Op.ADD"
        assert repr(Op.DIV) == "Op.DIVU"


class TestIntegerHelpers:
    @pytest.mark.parametrize("width, expected", [(1, 1), (8, 0xFF), (64, (1 << 64) - 1), (0, -1)])
    def test_mask(self, width, expected):
        assert mask(width) == expected

    @pytest.mark.parametrize("value, width, unsigned, signed", [
        (-1, 8, 0xFF, -1), (0x80, 8, 0x80, -128), (0x7F, 8, 0x7F, 127), (0x1FF, 8, 0xFF, -1),
        (5, 0, 5, 5), (-5, 0, -5, -5), (1 << 63, 64, 1 << 63, -(1 << 63)),
    ])
    def test_signedness(self, value, width, unsigned, signed):
        assert to_unsigned(value, width) == unsigned
        assert to_signed(value, width) == signed


class TestConstruction:
    def test_var(self):
        assert Var("eax").width == 0
        assert Var("eax", 32).width == 32
        assert Var("eax", 32).name == "eax"

    @pytest.mark.parametrize("name", ["", 5, None, "a\nb", "a\x7fb", "x" * (MAX_NAME_LENGTH + 1), "\ud800"])
    def test_bad_names(self, name):
        with pytest.raises(ExprError):
            Var(name)

    @pytest.mark.parametrize("width", [-1, MAX_WIDTH + 1, True, 1.5, "8", None])
    def test_bad_widths(self, width):
        with pytest.raises(ExprError):
            Var("x", width)
        with pytest.raises(ExprError):
            Const(1, width)

    def test_const_normalisation(self):
        assert Const(-1, 8).value == 0xFF
        assert Const(256, 8).value == 0
        assert Const(-5).value == -5
        assert Const(-1, 8).signed_value == -1
        assert Const(0x7F, 8).signed_value == 127
        assert Const((1 << MAX_WIDTH) - 1).value == (1 << MAX_WIDTH) - 1

    @pytest.mark.parametrize("value", [True, False, 1.0, "1", None, 1 << MAX_WIDTH, -(1 << MAX_WIDTH) - 1])
    def test_bad_const_values(self, value):
        with pytest.raises(ExprError):
            Const(value)

    def test_int_subclasses_become_plain_ints(self):
        class Small(enum.IntEnum):
            FIVE = 5

        node = Const(Small.FIVE, 8)
        assert type(node.value) is int and node.value == 5
        assert type(Var("x", Small.FIVE).width) is int

    def test_binop_validation(self):
        with pytest.raises(ExprError):
            BinOp(Op.NOT, a, b)
        with pytest.raises(ExprError):
            BinOp("add", a, b)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            BinOp(Op.ADD, a, 1)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            BinOp(Op.ADD, Store(a, b), b)

    def test_unary_validation(self):
        with pytest.raises(ExprError):
            UnaryOp(Op.ADD, a)
        with pytest.raises(ExprError):
            UnaryOp(Op.NOT, "a")  # type: ignore[arg-type]

    def test_memory(self):
        load = Load(a, 4)
        assert load.size == 4 and load.width == 32
        assert Load(a).width == 0
        store = Store(a, b, 8)
        assert store.size == 8 and store.width == 0
        for size in (-1, MAX_LOAD_SIZE + 1, True, 1.0):
            with pytest.raises(ExprError):
                Load(a, size)
        with pytest.raises(ExprError):
            Load(Store(a, b))
        with pytest.raises(ExprError):
            Store(a, Store(a, b))

    def test_call(self):
        call = Call(a, [b, c])
        assert call.args == (b, c)
        assert call.children() == (a, b, c)
        assert Call(a).args == ()
        with pytest.raises(ExprError):
            Call(a, 5)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            Call(a, "ab")  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            Call(a, [Var("x")] * (MAX_CALL_ARGS + 1))
        with pytest.raises(ExprError):
            Call(a, [1])  # type: ignore[list-item]

    def test_phi(self):
        phi = Phi([Var("x#1", 32), Var("x#2", 32)])
        assert phi.width == 32
        assert Phi([Var("x#1", 32), Var("x#2", 16)]).width == 0
        assert Phi([WildExpr("p"), Var("x")]).vars[0] == WildExpr("p")
        for bad in ([], [Const(1)], [BinOp(Op.ADD, a, b)], 5, "ab", [Var("x")] * (MAX_PHI_SOURCES + 1)):
            with pytest.raises(ExprError):
                Phi(bad)  # type: ignore[arg-type]

    def test_opaque(self):
        node = Opaque("&var_10", 64, "MLIL_ADDRESS_OF")
        assert (node.text, node.width, node.tag) == ("&var_10", 64, "MLIL_ADDRESS_OF")
        for text in ("", "a\nb", 5, "x" * 513):
            with pytest.raises(ExprError):
                Opaque(text)  # type: ignore[arg-type]
        with pytest.raises(ExprError):
            Opaque("x", 0, "t" * 65)
        with pytest.raises(ExprError):
            Opaque("x", 0, None)  # type: ignore[arg-type]

    def test_abstract_base(self):
        with pytest.raises(TypeError):
            Expr()


class TestStructure:
    def test_structural_equality_and_hash(self):
        left = BinOp(Op.ADD, Var("a", 32), Const(1, 32), 32)
        right = BinOp(Op.ADD, Var("a", 32), Const(1, 32), 32)
        assert left == right and left is not right
        assert hash(left) == hash(right)
        assert left != BinOp(Op.ADD, Var("a", 32), Const(1, 32), 16)
        assert left != BinOp(Op.SUB, Var("a", 32), Const(1, 32), 32)
        assert Var("a") != Opaque("a")
        assert Var("a") != Var("a", 8)
        assert (Var("a") == "a") is False
        assert (Var("a") != "a") is True
        assert Var("a").__eq__("a") is NotImplemented
        assert Var("a").__ne__("a") is NotImplemented
        assert len({left, right, Var("a")}) == 2

    def test_counts(self):
        tree = BinOp(Op.ADD, BinOp(Op.MUL, a, b), Load(c, 4))
        assert tree.node_count == node_count(tree) == 6
        assert tree.depth == 3
        assert a.depth == 1

    @pytest.mark.parametrize("node", [
        BinOp(Op.ADD, a, b, 8), UnaryOp(Op.ZX, a, 64), Load(a, 2), Store(a, b, 4),
        Call(a, [b, c]), Phi([Var("x#1"), Var("x#2")]),
    ])
    def test_with_children_round_trip(self, node):
        assert node.with_children(node.children()) is node
        rebuilt = node.with_children([Var(f"n{i}") for i in range(len(node.children()))])
        assert type(rebuilt) is type(node)
        assert rebuilt.children() == tuple(Var(f"n{i}") for i in range(len(node.children())))
        assert rebuilt._own() == node._own()
        with pytest.raises(ExprError):
            node.with_children(list(node.children()) + [Var("extra")])

    def test_leaf_with_children(self):
        assert a.with_children([]) is a
        with pytest.raises(ExprError):
            a.with_children([b])

    def test_iter_nodes_is_preorder(self):
        tree = BinOp(Op.ADD, BinOp(Op.MUL, a, b), c)
        assert list(iter_nodes(tree)) == [tree, tree.left, a, b, c]
        assert list(tree.walk()) == list(iter_nodes(tree))

    def test_immutability(self):
        with pytest.raises(AttributeError):
            a.name = "z"  # type: ignore[misc]
        with pytest.raises(AttributeError):
            del a.name  # type: ignore[misc]

    def test_copy_and_pickle(self):
        tree = BinOp(Op.XOR, Call(a, [Const(-3)]), Phi([Var("p#1", 8)]), 8)
        assert copy.copy(tree) is tree
        assert copy.deepcopy(tree) is tree
        assert pickle.loads(pickle.dumps(tree)) == tree
        assert pickle.loads(pickle.dumps(Opaque("t", 8, "tag"))) == Opaque("t", 8, "tag")

    def test_repr(self):
        assert repr(BinOp(Op.ADD, a, Const(1))) == "BinOp(Op.ADD, Var('a'), Const(1))"
        assert repr(BinOp(Op.ADD, a, Const(1), 8)) == "BinOp(Op.ADD, Var('a'), Const(1), 8)"
        assert repr(UnaryOp(Op.NOT, a)) == "UnaryOp(Op.NOT, Var('a'))"
        assert repr(UnaryOp(Op.NOT, a, 8)) == "UnaryOp(Op.NOT, Var('a'), 8)"
        assert repr(Var("a", 8)) == "Var('a', 8)"
        assert repr(Const(3, 8)) == "Const(3, 8)"
        assert repr(Load(a, 4)) == "Load(Var('a'), 4)"
        assert repr(Call(a, [b])) == "Call(Var('a'), (Var('b'),))"
        assert repr(Opaque("t")) == "Opaque('t')"
        assert repr(Opaque("t", 8)) == "Opaque('t', 8)"
        assert repr(Opaque("t", 8, "g")) == "Opaque('t', 8, 'g')"

    def test_depth_limit(self):
        deep = chain(MAX_DEPTH)
        assert deep.depth == MAX_DEPTH
        with pytest.raises(ExprError):
            UnaryOp(Op.NOT, deep)
        twin = chain(MAX_DEPTH)
        assert deep == twin and hash(deep) == hash(twin)
        assert deep != UnaryOp(Op.NEG, chain(MAX_DEPTH - 1))

    def test_node_limit(self):
        level = [Var(f"v{i}") for i in range(2048)]
        while len(level) > 1:
            level = [BinOp(Op.ADD, level[i], level[i + 1]) for i in range(0, len(level), 2)]
        root = level[0]
        assert root.node_count == 4095 <= MAX_NODES
        with pytest.raises(ExprError):
            BinOp(Op.ADD, root, BinOp(Op.ADD, a, b))
