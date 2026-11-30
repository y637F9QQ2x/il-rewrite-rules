# IL Rewrite Rules

User-defined simplification rules for Binary Ninja's Medium Level IL (MLIL).

You write rules such as `(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y` in a small text
language. The plugin checks each rule for equivalence, finds the MLIL (or
HLIL) expressions it matches, and either reports them (with optional
comments) or, if you turn on the rewrite activity, rewrites the MLIL before
High Level IL is generated, so the decompiler shows the simplified code.

## Quick start

1. **Plugins > IL Rewrite Rules > Find Simplifications in Current Function**
   shows what the active rules would simplify. Nothing in the IL changes.
2. **Rewrite IL of Current Function** turns the rewrite activity on for that
   function and reanalyzes it; its MLIL and HLIL then show the simplified
   expressions. **Show IL Rewrites Applied to Current Function** lists what
   was replaced, and **Restore Original IL of Current Function** undoes it.
3. Add your own rules in Settings (`ilRewrite.userRules`) or in a rules file
   (`ilRewrite.rulesFile`), then run **Reanalyze with Current Rules**.

## Commands

All commands are under **Plugins > IL Rewrite Rules**.

| Command | What it does |
| --- | --- |
| Find Simplifications in Current Function | Runs the active rules over the function's MLIL (or HLIL, see `ilRewrite.analysisLevel`) and shows a report of every expression that would change. With `ilRewrite.annotate` on, writes a comment at each one. The IL is not changed. |
| Find Simplifications in Current Function (HLIL) | The same on the function's HLIL, the decompiler output. |
| Find Simplifications in All Functions | The same for every function, in a cancellable background task. |
| Rewrite IL of Current Function | Enables the MLIL rewrite activity for this function only and reanalyzes it. |
| Restore Original IL of Current Function | Disables the activity for this function and reanalyzes it. |
| Show IL Rewrites Applied to Current Function | Lists every expression the activity replaced in this function during this session, with the rules that fired. |
| Reanalyze with Current Rules | Reloads the rules from the current settings and reanalyzes every function. Use it after you change rules: functions that were already analyzed keep their old rewrites until they are analyzed again. |
| Verify Active Rules | Re-checks every active rule with the equivalence checker and reports pass/fail with counterexamples. |
| Show Active Rules | Lists the active rules (with their source and how they terminate), every rule that was rejected with the reason, and every use the soundness guard blocked. |
| Test a Rule... | Asks for a rule, verifies it, and reports in one window the verdict and where it would apply in the whole binary. A failing rule is marked FAIL at the top; its matches are still listed so you can see where it would be wrong. Nothing is modified. |
| Test a Rule on Current Function... | The same, limited to the current function. |
| Export Rules... | Writes your rules (from settings and the rules file) to a rules file, or, if you choose, every active rule including the bundled packs. |
| Export Last Findings... | Saves the findings of the last Find or Test report as CSV, or as JSON when the file name ends in `.json`. The `forwarded` column is `true` for findings that look through single-use temporaries: their `before` expression has those temporaries substituted and does not occur in the IL as written. |
| Remove IL Rewrite Comments | Removes the comment lines this plugin wrote (they start with `[il-rewrite]`). Your own comment text is kept. |

The Find commands never change the IL. Their report says so at the top, says
how many rules are active, lists rejected rules and settings problems, and
links every address and function name: click one to navigate to it. Comments
are written in one undoable transaction, and the report says how many were
written. A later run replaces the old lines, and the addresses are kept in
the view metadata (`il_rewrite.annotations`) so that Remove IL Rewrite
Comments can find them again. A cancelled run writes no comments.

If the rewrite activity already ran on a function, the Find commands analyse
the rewritten MLIL, and their report says how many expressions the activity
had changed.

## Rewriting MLIL during analysis

The plugin adds a workflow activity named `analysis.plugins.ilRewriteRules`
right after `core.function.generateMediumLevelIL`. It is added to
`core.function.metaAnalysis` and, if present, `core.function.objectiveC`. The
activity is **disabled by default**. Binary Ninja creates a control setting
named after the activity. Enable it for one function with **Rewrite IL of
Current Function** (or the function's *Function Analysis* menu), or for a
whole binary in Settings.

When it runs, the activity copies the function's MLIL with `translate`. Every
value expression that the active rules change is emitted in its simplified
form. When some rule matches stores or calls, store and call statements are
rewritten as a whole (a call rewritten into a value becomes an assignment to
the call's single output). The new function is finalized, its SSA form is
regenerated, and it replaces the old MLIL. If nothing changed, the MLIL is
left alone. A result is emitted only if it can be built from constants, the
supported operations, loads, reads of variables the expression already read,
and copies of original sub-expressions. A comparison replaced by a constant
gets the size its statement expects, and a constant computed from a pointer
is emitted as a pointer, so HLIL keeps data references. If any exception
occurs, the original MLIL is kept and an error is logged.

Every rewrite is recorded for the session (see **Show IL Rewrites Applied to
Current Function**), and the log gets one line per function that changed.
The activity reads the rules when a function is analysed: after you change
rules, run **Reanalyze with Current Rules** (or reanalyze the function).

### Looking through temporaries

Compiled code spreads an expression over several statements:
`rax = a & b; rdi = a ^ b; return rdi + rax*2`. With
`ilRewrite.forwardTemporaries` on (the default), each expression is also
matched with the single-use temporaries it reads substituted in (through MLIL
SSA: a variable with one plain definition and one use, whose definition calls
nothing and reads memory in the same state as the use). Such a result is
reported, or emitted, only when it is smaller than simplifying each statement
on its own, so the definitions are not just copied into their uses. The
rewrite activity emits it only when every variable it reads still holds, at
the use site, the SSA version the temporaries read. The report marks these
findings and shows the substituted expression in its Before column.

## Rule language

A rule is `name: pattern => replacement`. The name is optional. Unnamed rules
are called `user_<n>` (from settings) or `file_<line>` (from the rules file).
You can add `where` conditions, and `@ 8, 32` at the end to restrict a rule
to expressions of those widths in bits:

```
rotate: (?x << ?a:const) | (?x u>> ?b:const) => rol(?x, ?a) where ?a + ?b == W, ?a != 0, ?b != 0, ?a u< W
shift: ?x * ?c:const => ?x << log2(?c) where pow2(?c)
mask32: ?x & 0xffffffff => ?x @ 32
```

| Syntax | Meaning |
| --- | --- |
| `?x` | wildcard: any expression |
| `?x:var` | any variable |
| `?c:const` | any constant |
| `?c:const{ne 0, mask 8, eq 5, complement ?d}` | a constant with constraints: equal / not equal (modulo its width), fits in the low N bits, bitwise complement of the constant bound to `?d` |
| `?x::32` | a wildcard that only matches 32-bit expressions (any kind can carry a width) |
| `eax`, `` `cond:0` ``, `eax#3` | a specific variable (quoted for unusual names, `#n` = SSA version) |
| `5`, `0x10`, `0b101`, `0o17`, `-1` | constants; a constant without a width matches any width modulo that width, so `-1` matches `0xff` at 8 bits |
| `~a`, `-a` | bitwise not, negation |
| `*` `u/` `s/` `u%` `s%` | multiply, unsigned/signed divide and remainder |
| `+` `-` | add, subtract |
| `<<` `u>>` `s>>` | shift left, logical and arithmetic shift right |
| `s<` `u<` `s<=` `u<=` `s>` `u>` `s>=` `u>=` | signed/unsigned comparisons |
| `==` `!=` | equality |
| `&` then `^` then `\|` | bitwise and, xor, or (lowest precedence, as in C) |
| `rol(a, n)`, `ror(a, n)`, `sx(a)`, `zx(a)`, `low(a)`, `bool_to_int(a)` | rotations, sign/zero extension, low part, boolean to integer; an optional size suffix such as `sx.q(a)` sets the width |
| `mulu_dp(a, b)`, `muls_dp`, `divu_dp`, `divs_dp`, `modu_dp`, `mods_dp` | double-precision multiply, divide and remainder (written with their expansion, see below) |
| `adc(a, b, c)`, `sbb(a, b, c)`, `rlc.d(a, n, c)`, `rrc.d(a, n, c)` | add/subtract with carry, rotate through carry |
| `test_bit(a, n)`, `add_overflow(a, b)`, `field.b(x, 1)`, `split.q(h, l)` | bit test, signed overflow of `a + b`, the byte at offset 1 of `x`, `h:l` |
| `[a]`, `[a].d`, `load(a, 3)` | memory loads (`.b .w .d .q .t .o` = 1, 2, 4, 8, 10, 16 bytes) |
| `[a].d = v`, `call(f, a, b)`, `phi(a, b)` | stores, calls and phis (statement patterns, see below) |
| `e::32` | explicit width in bits |
| `W`, `popcount(c)`, `log2(c)`, `pow2(c)` | in the replacement and `where` only: the matched width, set-bit count, index of the highest set bit, 1 for powers of two |

Operator precedence and associativity follow C. All binary operators are left
associative. A `-` written directly in front of a number is part of the
constant, so `-(5)` is the negation of 5. Ambiguous C spellings (`<`, `>`,
`<=`, `>=`, `>>`, `/`, `%`) are rejected with a hint, so a rule cannot silently
pick signed or unsigned semantics. `#` starts a comment. In the replacement
and `where` clause, `W` is the width of the matched expression; write `` `W` ``
for a variable of that name.

`where` conditions are evaluated at the matched width over the constants the
pattern bound. They follow C precedence like the rest of the language, so
write `(?a ^ ?b) == 0`, not `?a ^ ?b == 0` (which is `?a ^ (?b == 0)`; Show
Active Rules prints the parentheses it actually uses). Constant parts of a replacement (`?a + ?b`, `log2(?c)`,
`W - 1`) are always evaluated when the rule fires, whatever
`ilRewrite.foldConstants` says.

The double-precision, carry, bit-test, field and split forms are written with
the same expansion the plugin uses for the MLIL operations of those names:
`mulu_dp.q(a, b)` is `zx.q(a) * zx.q(b)`, `divu_dp.d(a, b)` is
`low.d(a u/ zx.q(b))`, `adc(a, b, c)` is `(a + b) + zx(c)`, `test_bit(a, n)` is
`((a u>> n) & 1) != 0`, `field.b(x, 1)` is `low.b(x u>> 8)` and
`split.q(h, l)` is `(zx.q(h) << 32) | zx.q(l)`. So rules see through those
operations, and the checker verifies them exactly.

Matching rules:

* A wildcard that occurs twice must match structurally equal sub-expressions.
* For ADD, MUL, AND, OR, XOR, `==` and `!=`, the operands are tried in both
  orders, with backtracking. So `?x ^ ?y` matches `b ^ a`, and the MBA pattern
  above matches all 16 orderings of its operands.
* Chains of one associative operation are matched in any grouping, and a rule
  can match part of a longer chain: `((a ^ b) + c) + 2*(a & b)` becomes
  `(a + b) + c`.
* Each pattern also matches its common alternative spellings: `2*e`, `e << 1`
  and `e + e`; `e - 5` and `e + -5`; `a u< b` and `b u> a` (and the other
  mirrored comparisons).
* `low.d(...)` is pushed through `+ - * & | ^ ~` and negation when that lets a
  rule fire, and `low.d(zx.q(x))` is reduced to `x`. So width-mixed code such
  as `low.d(zx.q(a ^ b) + zx.q(a & b) * 2)` (32-bit code that went through
  64-bit registers) still matches the 32-bit MBA rule.
* Under a node of known width, operands that MLIL requires to have the same
  width must have it. Shift amounts, extension operands, addresses and call
  arguments are exempt. A comparison is a boolean that takes the width of its
  consumer, so `(a == b) | 0` at 8 bits matches `?x | 0` even though `a` and
  `b` are 32-bit.
* New nodes in a replacement take the width of the matched expression. A
  rewrite that would change the expression's width, or build operands of
  mismatched widths, is discarded.

Statement patterns: a store pattern (`[?a].d = ?v`) or a call pattern
(`call(?f, ?x)`) is matched against whole store and call statements, and the
rewrite activity re-emits them. A phi pattern (`phi(?a, ?a) => ?a`) is matched
against the SSA form's phi statements in reports only; phis do not exist in
the MLIL the activity rewrites.

Rules file: UTF-8 text with one rule per line. Blank lines and lines starting
with `#` are ignored. Bad lines are reported with their line number and
skipped. A rule identical to an active one (same name and text, as in a file
written by Export Rules with the bundled packs) is skipped silently.

## Termination

A rule is *shrinking* if every instance of its replacement is smaller than
the matched instance of each spelling of its pattern: it has fewer nodes, or
as many nodes and fewer unary operations (so `-~?x => ?x + 1` is shrinking).
A constant part of the replacement counts as one node. This is checked
statically, and every rewrite with a shrinking rule decreases the pair (node
count, unary-operation count) of the expression. All bundled rules are
shrinking. Rules that are not shrinking are allowed, but each may
fire at most 32 times per expression. The engine also stops after
`ilRewrite.maxIterations` rounds and 10,000 rewrites per expression, so it
halts for any rule set. A rule that swaps `?x + ?y => ?y + ?x` is a test case
for this.

## Equivalence checking

Each side of a rule is evaluated at a fixed width with wrap-around arithmetic.
Unsigned and signed division follow C semantics: they truncate, and the
remainder takes the sign of the dividend. Division by zero and the signed
`MIN / -1` overflow count as undefined. Rotations use the amount modulo the
width. A shift by the width or more is checked under both conventions
processors use (the result is 0 or the sign fill, or the amount is taken
modulo the width), so a rule must hold whatever the architecture does:
`?x << 8 => 0 @ 8` is rejected.

* **Operand widths.** The operand of `sx`/`zx`/`low`/`bool_to_int`, the
  operands of a nested comparison, shift amounts, addresses and call
  arguments do not get their width from their parent, so the checker tries
  them at other widths too (8, 16, 32, 64 and 128 bits for extension operands
  and comparisons, the root width and 8 bits for shift amounts). For example
  `sx(?x) => zx(?x)` is rejected at 16 bits with `?x` an 8-bit `0x80`.
* **Soundness guard.** When a rule is about to fire with a width combination
  that was not checked (a 128-bit expression, an operand width not tried),
  that exact combination is checked first, and the rule is blocked there if
  it fails. Blocked uses are listed by Show Active Rules and in the Find
  reports. An expression or operand of unknown width is never rewritten.
* The inputs are drawn from a deterministic generator seeded with the rule
  text. They mix uniform values, corner cases (0, 1, all ones, the sign bit and
  so on), values related to earlier draws (equal, complement, negation,
  successor), small shift amounts and, for constant wildcards, powers of two.
  A `where` condition of the form `?a == expr` (or `?a + ?b == W` and
  similar) is solved for one wildcard instead of waiting for a lucky draw.
* **The rule's own constants.** Random 32- or 64-bit values almost never hit
  `?x == 0xdeadbeef`, so every input is also tried at values derived from the
  literals of the rule (each constant `c`, `c + 1`, `c - 1`, `~c`, `-c`, and
  `c ^ k`, `c + k`, `c - k` for two constants), and every comparison in the
  rule is solved for one input so that its operands are equal or one apart:
  through `+`, `-`, `^`, `~`, negation, multiplication by a constant (with the
  modular inverse of its odd part), squares (`?x * ?x`, with a square root
  modulo 2^W), masks (`&`, `|`), shifts and rotations by a known amount,
  signed and unsigned division and remainder (on either side) and the
  extensions. When that cannot hit the target exactly, for example because
  the input occurs more than once as in `?x * (?x + 1)`, the input is
  searched for one bit at a time from the lowest bit; for `+ - * & | ^ ~` and
  negation that search finds a solution whenever one exists. So
  `(?x ^ 0x5a5a5a5a) == 0x12345678 => 0 @ 32`,
  `(?x + 0x1000) u< 0x10 => 0 @ 32`,
  `?x * 0x12345 == 0x9876543 => 0 @ 32`, `(?x * ?x) == 0x10000 => 0 @ 32` and
  `?x s% 0x100 == -5 => 0 @ 32` are rejected with a counterexample.
* **Widths a rule cannot match.** A sized wildcard or operand in a same-width
  position fixes the width of the whole pattern: `?x::32 & 0xffffffff => ?x`
  and `zx.q(?x::32) & 0xffffffff => zx.q(?x)` can only match 32- and 64-bit
  expressions. At the other widths they are reported as "does not apply"
  (nothing to check), not as failures, so no `@` restriction is needed.
* Undefined behaviour must match on both sides. For example `?x u/ ?x => 1` is
  rejected because it hides a division by zero.
* Loads, calls and opaque nodes are treated as uninterpreted functions, shared
  by both sides of a sample. For example `[?a] ^ [?a] => 0` passes and
  `[?a] ^ [?b] => 0` fails. Their values are fixed per sample before it is
  evaluated, so a comparison with one (`?x == [?a].d + 0x1234`) is solved
  like any other.
* When the whole input space fits in the sample count, or has at most 65,536
  points of at most 8-bit values (for example two 8-bit wildcards), every
  input is checked. The result is then marked as exhaustive, which is a proof
  for that width combination. Otherwise, for rules with up to four inputs,
  every combination of the values 0 to 15 is checked at the real width as
  well as the random samples. For rules built from `+ - * & | ^ ~` and
  negation (whose low bits depend only on the low bits of their inputs) that
  covers every 4-bit input, so it is a proof at 4 bits; any failure it finds
  is a real counterexample at the checked width. Beyond that, a pass is
  strong evidence, not a proof, unless z3 proves it (see below).
* **Optional SMT proofs.** If the Python that Binary Ninja uses can import
  z3 (`pip install z3-solver` into that Python), every width combination that
  sampling passed and did not check exhaustively is also handed to z3, as
  bit vectors with the same semantics (both shift conventions, matching
  undefined behaviour, loads, calls and opaque nodes as uninterpreted
  functions). If z3 proves it, the result says "proved with an SMT solver".
  If z3 finds a counterexample, both sides are evaluated there, and the rule
  is rejected only if they really differ, with the counterexample marked as
  found by the SMT solver; `((?x u/ 3) * ?x) == 0x5555 => 0 @ 32` is caught
  this way. For rules with loads, calls, phis or opaque values the model's
  values cannot be replayed like that, so their counterexamples are ignored. A query that times out (1 second
  per width combination and shift convention, 8 seconds in all per rule and
  session) leaves the sampled verdict. `ilRewrite.smtProof` turns this off;
  without z3 it has no effect.
* A failing rule is reported with a counterexample, including the operand
  widths that broke it.

With `ilRewrite.verifyUserRules` on (the default), user rules and file rules
are checked when they load, at their `@` widths or at 8, 16, 32 and 64 bits,
and the soundness guard checks any other use before it happens. Rules that
fail are not used; they are listed by Show Active Rules, in the Find reports
and in the log. With it off, user and file rules are used everywhere without
checks; use that only for rules you have proven yourself.

## Bundled rule packs

| Pack | Rules | Enabled by default |
| --- | --- | --- |
| `opaque_predicates` | `?x ^ ?x => 0`, `?x \| ~?x => -1`, `?x & ~?x => 0`, `?x - ?x => 0`, `?x ^ 0 => ?x`, `?x \| 0 => ?x`, `?x & -1 => ?x` | yes |
| `mba_identities` | `(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y`, `(?x \| ?y) - (?x ^ ?y) => ?x & ?y` | yes |
| `algebraic` | 35 rules: neutral and absorbing elements, idempotence, double negation, two's complement forms (`~?x + 1 => -?x`, `-~?x => ?x + 1`, `~-?x => ?x - 1`...), `?x ^ (?y ^ ?x) => ?y`, constant reassociation (`(?x + ?a:const) + ?b:const => ?x + (?a + ?b)`, the mixed `+`/`-` forms and the same for `-`, `*`, `&`, `\|`, `^`), absorption, De Morgan, `0 - ?x => -?x` | no |
| `mba_extended` | 15 further mixed boolean-arithmetic forms of `+`, `-`, `^`, `\|`, `&`, such as `(?x & ?y) ^ (?x \| ?y) => ?x ^ ?y` and `2*(?x \| ?y) - (?x ^ ?y) => ?x + ?y` | no |
| `opaque_extended` | 8 always-true or always-false bit tests, such as `(?x * (?x + 1)) & 1 => 0` and `(?x * (?x + 1)) u% 2 => 0` | no |

The test suite checks every spelling of every bundled rule at 8, 16, 32 and
64 bits for every operand-width combination the checker tries. It also checks
that each rule matches and rewrites an instance of itself, including an
instance with its commutative operands swapped. At any other width the
soundness guard checks a bundled rule like any other.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `ilRewrite.packs` | `opaque_predicates`, `mba_identities` | Bundled packs to use |
| `ilRewrite.userRules` | (empty) | Extra rules, one per entry |
| `ilRewrite.rulesFile` | (empty) | Path of a rules file (with a file picker; read again when its size or modification time changes) |
| `ilRewrite.verifyUserRules` | on | Reject user/file rules that fail the equivalence check, and check other widths before use |
| `ilRewrite.smtProof` | on | Also prove checks with z3 when the `z3-solver` package is installed (see above) |
| `ilRewrite.verifySamples` | 2000 | Samples per width and operand-width combination for that check (100 to 100000) |
| `ilRewrite.maxIterations` | 100 | Rewriting rounds per expression |
| `ilRewrite.foldConstants` | on | Evaluate operations whose operands are all constants, for example `0 + 5` after a rule fired |
| `ilRewrite.volatileLoads` | off | Never treat two memory reads as equal (for memory-mapped I/O) |
| `ilRewrite.forwardTemporaries` | on | Also match expressions together with the single-use temporaries they read |
| `ilRewrite.analysisLevel` | `mlil` | IL the Find commands examine (`mlil` or `hlil`) |
| `ilRewrite.annotate` | on | Write comments when a Find command runs |

All settings except `ilRewrite.rulesFile` can also be set per binary
(resource scope). The workflow activity reads them for the view being
analysed.

## Limits

* MLIL operations outside the supported set become opaque leaves. Examples are
  floating point, intrinsics, `undefined` and address-of. A wildcard can match
  such a leaf, and its operands are analysed separately. `undefined` and
  similar operations never compare equal to each other. Variable fields
  (`rax.eax`) are modelled only on little-endian architectures and for typed
  variables; double-precision operations, carries and splits only when their
  sizes are consistent. Otherwise they are opaque too.
* HLIL is analysed for reports only; the rewrite activity works on MLIL (and
  so changes the HLIL generated from it).
* Expressions deeper than 128 levels, or larger than 4096 nodes, are split.
  The part below the cut is analysed on its own, so a pattern that spans the
  cut is not found.
* Two distinct variables with the same display name are kept apart (`x`,
  `x~2`), also inside opaque leaves. Two reads of the same variable inside
  one expression are treated as equal. So are two loads from the same
  address, unless `ilRewrite.volatileLoads` is on.
* The rewrite log of **Show IL Rewrites Applied to Current Function** is kept
  in memory for the session; after a restart it fills again as functions are
  analysed.
* The equivalence checker samples values; it is exhaustive only for small
  input spaces (see above); without z3, any other pass is evidence, not a proof.
  With z3, hard nonlinear checks can time out and stay sampled, for
  example `(?x & ?y) * (?x | ?y) + (?x & ~?y) * (~?x & ?y) => ?x * ?y` at 32
  and 64 bits.
* The automated tests run against a fake `binaryninja` module that models the
  parts of the API the plugin uses. When a Binary Ninja installation is found,
  the API names, signatures and enum values that the plugin and the fake
  depend on are checked against its Python sources. The suite does not drive
  a live Binary Ninja core.

## Development

The plugin targets Python 3.10 to 3.13. `il_rewrite/core` is pure standard
library: the expression model, DSL lexer, parser and printer, matcher,
rewriter, canonical forms, evaluator, equivalence checker, soundness guard,
rule packs, rule files, annotations and reports. Only
`il_rewrite/bn_adapter.py` and `il_rewrite/plugin.py` import `binaryninja`.
The optional z3 back end, `il_rewrite/smt.py`, sits outside the core and
imports `z3` only when it is first used; its tests are skipped when z3 is
not installed.

```
python -m pytest tests/ -v
python -m pytest tests/ --cov=il_rewrite --cov-branch   # core coverage must stay at or above 90%
```

The suite covers the following:

* known-answer vectors and an independent reference for every operation;
* a lossless print/parse round trip for random expressions, patterns, rules
  and rules files;
* seeded fuzzing of every parser and of the matcher, engine and checker
  (2000 or more iterations each);
* a soundness check that the full bundled rule set never changes the value of
  randomly generated, width-consistent expressions;
* the checker's verdicts on rules that are wrong only at some operand width;
* tests of the adapter and plugin against the fake API, and static checks of
  the engineering rules.

## License

MIT, Copyright (c) 2026 Kazuma Matsumoto. See [LICENSE](LICENSE).
