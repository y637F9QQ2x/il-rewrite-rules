# IL Rewrite Rules

User-defined simplification rules for Binary Ninja's Medium Level IL (MLIL).

You write rules such as `(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y` in a small text
language. The plugin checks your rules for equivalence (unless you turn that
off), finds the MLIL (or HLIL) expressions they match, and either reports them
(with optional comments) or, if you turn on the rewrite activity, rewrites the
MLIL before High Level IL is generated, so the decompiler shows the simplified
code.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`), or
copy (or clone) this repository into the Binary Ninja user plugin directory
(`Plugins > Open Plugin Folder...`) and restart Binary Ninja. It needs Binary
Ninja build 10601 or later with Python 3 and no other packages. Optionally,
install the `z3-solver` package into the Python that Binary Ninja uses to
prove rules with an SMT solver (see "Equivalence checking").

## Quick start

1. **Plugins > IL Rewrite Rules > Find Simplifications in Current Function**
   shows what the active rules would simplify. Nothing in the IL changes.
2. **Rewrite IL of Current Function** turns the rewrite activity on for that
   function and reanalyzes it; its MLIL and HLIL then show the simplified
   expressions. **Show IL Rewrites Applied to Current Function** lists what
   was replaced, and **Restore Original IL of Current Function** undoes it.
3. Add your own rules in Settings (`il_rewrite.userRules`) or in a rules file
   (`il_rewrite.rulesFile`), then run **Reanalyze with Current Rules**.

## Commands

All commands are under **Plugins > IL Rewrite Rules**.

| Command | What it does |
| --- | --- |
| Find Simplifications in Current Function | Runs the active rules over the function's MLIL (or HLIL, see `il_rewrite.analysisLevel`) and shows a report of every expression that would change. With `il_rewrite.annotate` on, writes a comment at each one. The IL is not changed. |
| Find Simplifications in Current Function (HLIL) | The same on the function's HLIL, the decompiler output. |
| Find Simplifications in All Functions | The same for every function, in a cancellable background task. |
| Rewrite IL of Current Function | Enables the MLIL rewrite activity for this function only and reanalyzes it. |
| Restore Original IL of Current Function | Disables the activity for this function and reanalyzes it. |
| Show IL Rewrites Applied to Current Function | Lists every expression the activity replaced in this function during this session, with the rules that fired. |
| Reanalyze with Current Rules | Reloads the rules from the current settings and reanalyzes every function. With `il_rewrite.verifyUserRules` on, it first verifies the user and file rules in a cancellable background task, then reanalyzes; if you cancel that task, nothing is reanalyzed. Use it after you change rules: functions that were already analyzed keep their old rewrites until they are analyzed again. |
| Verify Active Rules | Re-checks every active rule with the equivalence checker and reports pass/fail with counterexamples. |
| Show Active Rules | Lists the active rules (with their source and how they terminate), every rule that was rejected with the reason, and every use the soundness guard blocked. |
| Test a Rule... | Asks for a rule, verifies it, and reports in one window the verdict and where it would apply in the whole binary. A failing rule is marked FAIL at the top; its matches are still listed so you can see where it would be wrong. Nothing is modified. |
| Test a Rule on Current Function... | The same, limited to the current function. |
| Export Rules... | Writes your rules (from settings and the rules file) to a rules file, or, if you choose, every active rule including the bundled packs. |
| Export Last Findings... | Saves the findings of the last Find or Test report as CSV, or as JSON when the file name ends in `.json`. The `forwarded` column is `true` for findings that look through single-use temporaries: their `before` expression has those temporaries substituted and does not occur in the IL as written. |
| Remove IL Rewrite Comments | Removes the comment lines this plugin wrote (they start with `[il-rewrite]`). Your own comment text is kept. It runs in a cancellable background task; comments it did not reach stay recorded, so running it again removes them. |

The Find commands never change the IL. Their report says so at the top, says
how many rules are active, lists rejected rules and settings problems, and
links every address and function name: click one to navigate to it. Comments
are written in one undoable transaction, and the report says how many were
written. A later run replaces the old lines, and the addresses are kept in
the view metadata (`il_rewrite.state`) so that Remove IL Rewrite Comments can
find them again. Addresses that earlier releases kept under
`il_rewrite.annotations` are still read, and are moved to `il_rewrite.state`
the next time the list is saved. A cancelled run writes no comments. If that
metadata was written by a newer version of the plugin, it is left alone: the
Find commands report without writing comments, Remove IL Rewrite Comments
changes nothing, and the log says to update the plugin.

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
The activity reads the rules when a function is analysed. It runs on an
analysis thread, so it waits up to about 5 seconds for user and file rules
to be verified. If that takes longer, it applies only the rules verified by
then (and the bundled packs) and logs a warning; **Reanalyze with Current
Rules**, or a Find, Show, Verify or Export command, verifies the rest. After
you change rules, run **Reanalyze with Current Rules**: it verifies the rules
first and then reanalyzes every function. Reanalyzing a single function also
picks up the new rules, but only those verified within that wait.

### Looking through temporaries

Compiled code spreads an expression over several statements:
`rax = a & b; rdi = a ^ b; return rdi + rax*2`. With
`il_rewrite.forwardTemporaries` on (the default), each expression is also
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
`il_rewrite.foldConstants` says.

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
`il_rewrite.maxIterations` rounds and 10,000 rewrites per expression, so it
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
  session) leaves the sampled verdict. `il_rewrite.smtProof` turns this off;
  without z3 it has no effect.
* A failing rule is reported with a counterexample, including the operand
  widths that broke it.

With `il_rewrite.verifyUserRules` on (the default), user rules and file rules
are checked when they load, at their `@` widths or at 8, 16, 32 and 64 bits,
and the soundness guard checks any other use before it happens. Rules that
fail are not used. Neither are rules that were not verified: the checks of
one load share a work budget (see Limitations) and stop when the command is
cancelled or the rewrite activity's wait ends, and every rule they did not
reach is marked "not verified". Both kinds are listed by Show Active Rules,
in the Find reports and in the log. With it off, user and file rules are
used everywhere without checks; use that only for rules you have proven
yourself.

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

| Key | Title | Default | Meaning |
| --- | --- | --- | --- |
| `il_rewrite.packs` | Rule packs | `opaque_predicates`, `mba_identities` | Bundled packs to use |
| `il_rewrite.userRules` | User rules | (empty) | Extra rules, one per entry |
| `il_rewrite.rulesFile` | Rules file | (empty) | Path of a rules file (with a file picker; read again when its size or modification time changes) |
| `il_rewrite.verifyUserRules` | Verify user rules | on | Reject user/file rules that fail the equivalence check, and check other widths before use |
| `il_rewrite.smtProof` | Prove rules with z3 | on | Also prove checks with z3 when the `z3-solver` package is installed (see above) |
| `il_rewrite.verifySamples` | Verification samples | 2000 | Samples per width and operand-width combination for that check (100 to 100000; a value stored in a database is capped at 2000) |
| `il_rewrite.maxIterations` | Maximum rounds | 100 | Rewriting rounds per expression |
| `il_rewrite.foldConstants` | Fold constants | on | Evaluate operations whose operands are all constants, for example `0 + 5` after a rule fired |
| `il_rewrite.volatileLoads` | Treat loads as volatile | off | Never treat two memory reads as equal (for memory-mapped I/O); in HLIL this includes field and array reads |
| `il_rewrite.forwardTemporaries` | Look through temporaries | on | Also match expressions together with the single-use temporaries they read |
| `il_rewrite.analysisLevel` | Find commands analyse | `mlil` | IL the Find commands examine (`mlil` or `hlil`) |
| `il_rewrite.annotate` | Annotate findings | on | Write comments when a Find command runs |

All settings except `il_rewrite.rulesFile` and `il_rewrite.verifyUserRules` can
also be set per binary (resource scope); user rules stored in a database are
always checked unless you turn verification off in your user settings. A
database can set `il_rewrite.verifySamples` to at most 2000, so that it cannot
raise the cost of checking the rules it carries; a higher value stored there
is lowered to 2000 with a warning. The workflow activity reads the settings
for the view being analysed.

Earlier releases named these keys `ilRewrite.*` (for example
`ilRewrite.userRules`). Each setting lists its old key as an alias, Binary
Ninja's mechanism for renamed settings, so values saved under the old names,
in your settings or in a database, keep applying; nothing has to be changed by
hand.

## Limitations

* MLIL operations outside the supported set become opaque leaves. Examples are
  floating point, intrinsics, `undefined` and address-of. A wildcard can match
  such a leaf, and its operands are analysed separately. `undefined` and
  similar operations never compare equal to each other. Variable fields
  (`rax.eax`) are modelled only on little-endian architectures and for typed
  variables; double-precision operations, carries and splits only when their
  sizes are consistent. Otherwise they are opaque too.
* HLIL is analysed for reports only; the rewrite activity works on MLIL (and
  so changes the HLIL generated from it).
* In HLIL, a call or assignment nested inside an expression never compares
  equal to another one, so `rand() - rand()` is not reported as 0. Its
  operands are analysed on their own, and a call that is a whole expression
  is still matched by call rules. (In MLIL, calls and assignments are always
  statements.)
* Expressions deeper than 128 levels, or larger than 4096 nodes, are split.
  The part below the cut is analysed on its own, so a pattern that spans the
  cut is not found.
* Two distinct variables with the same display name are kept apart (`x`,
  `x~2`), also inside opaque leaves. Two reads of the same variable inside
  one expression are treated as equal. So are two loads from the same
  address, unless `il_rewrite.volatileLoads` is on (in HLIL, struct field,
  pointer field and array reads count as loads).
* The rewrite log of **Show IL Rewrites Applied to Current Function** is kept
  in memory for the session; after a restart it fills again as functions are
  analysed. It keeps the first 2,000 rewrites of a function (the report and
  a log warning give the real number) and the record of at most 20,000
  functions; past that the oldest record is dropped, with a log warning, and
  the report for that function says so.
* The Find commands stop at 5,000 findings in one function, and a run stops
  once a function brings its total to 50,000 findings or more (functions
  after it are not analysed); an HLIL analysis stops after 500,000 IL nodes
  of one function. A run that stops at a limit reports its counts as "at least",
  names the limit and the functions it cut short, and logs a warning;
  Export Last Findings repeats that note (the exported file itself has the
  same format). A report table lists at most 2,000 rows and says how many
  more were not shown.
* A rule may list at most 16 widths after `@`.
* Verifying the user and file rules of one load is bounded by a work budget
  of check steps (draws of inputs and evaluations of both sides). It is
  8,000,000 steps for every 2000 samples of `il_rewrite.verifySamples`,
  rounded up (400,000,000 at 100000). At the default 2000 samples that is
  about three times what all bundled rules would need as user rules. Rules
  it cannot reach are listed as "not verified" and not used.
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

## Prior art

IL Rewrite Rules owes its approach to earlier work. The projects below
developed and published rule-based, algebraic and solver-based simplification
of obfuscated expressions, most of them in far greater depth than this plugin,
and sincere thanks go to their authors for sharing their tools and research.
IL Rewrite Rules is a modest, independent helper with a narrower scope: it
applies rules that you write, plus a few bundled textbook identities, to
Binary Ninja's MLIL and HLIL, and can optionally rewrite MLIL during analysis.
It is not meant to replace any of these projects.

* [D-810](https://gitlab.com/eshard/d810) by eShard (AGPL-3.0): an IDA Pro
  plugin that deobfuscates Hex-Rays microcode during decompilation with
  pattern rules, including mixed boolean-arithmetic rules. Its fork
  [d810-ng](https://github.com/w00tzenheimer/d810-ng) by w00tzenheimer is
  also AGPL-3.0.
* [herast](https://github.com/Mizari/herast) by Mizari (no license file in the
  repository): an IDAPython framework that matches patterns in the Hex-Rays
  decompiler's AST and processes the matches with schemes. It is a rewrite of
  [HRAST](https://github.com/sibears/HRAST) by sibears (MIT).
* [gooMBA](https://github.com/HexRaysSA/goomba) by Hex-Rays (no license file in
  the repository; included with IDA Pro since version 8.3): a Hex-Rays
  decompiler plugin that simplifies mixed boolean-arithmetic expressions with
  heuristics, algorithms and z3 verification.
* [SSPAM](https://github.com/quarkslab/sspam) and
  [Arybo](https://github.com/quarkslab/arybo) by Quarkslab (BSD-3-Clause):
  simplification of mixed boolean-arithmetic expressions by pattern matching,
  and their manipulation and canonicalisation.
* [SiMBA](https://github.com/DenuvoSoftwareSolutions/SiMBA) and
  [GAMBA](https://github.com/DenuvoSoftwareSolutions/GAMBA) by Benjamin
  Reichenwallner and Peter Meerwald-Stadler of Denuvo (GPL-3.0): algebraic
  simplifiers for linear and general mixed boolean-arithmetic expressions.
* [msynth](https://github.com/mrphrazer/msynth) by Tim Blazytko and Moritz
  Schloegel (GPL-2.0): simplification of mixed boolean-arithmetic expressions
  with precomputed lookup tables and program synthesis.
  [obfuscation_analysis](https://github.com/mrphrazer/obfuscation_analysis) by
  Tim Blazytko and Nicolò Altamura (GPL-2.0), a Binary Ninja plugin, uses
  msynth to add the simplified form of a selected HLIL expression as a comment.
* [MBASED](https://github.com/bliutech/mbased) by Nitin Krishnaswamy, Sanjana
  Mandadi, Micah Nelson and Timothy Slater (MIT): a Binary Ninja plugin that
  simplifies mixed boolean-arithmetic expressions in MLIL and prints the
  results to the log.

Mixed boolean-arithmetic transforms were introduced by Yongxin Zhou, Alec
Main, Yuan X. Gu and Harold Johnson in "Information Hiding in Software with
Mixed Boolean-Arithmetic Transforms" (WISA 2007), and identities such as
`x + y == (x ^ y) + 2*(x & y)` are collected in Henry S. Warren, Jr.'s
*Hacker's Delight*.

No code from these projects is used; this implementation follows the public
Binary Ninja Python API documentation. No rule sets from them are used either:
the bundled rules are standard algebraic and mixed boolean-arithmetic
identities, written in this plugin's own rule language and checked by its test
suite. IL Rewrite Rules is not affiliated with or endorsed by any of these
projects, their authors or their organisations.

## Development

The plugin targets Python 3.10 to 3.13. `il_rewrite/core` is pure standard
library: the expression model, DSL lexer, parser and printer, matcher,
rewriter, canonical forms, evaluator, equivalence checker, soundness guard,
rule packs, rule-file parsing, annotations and reports. The core does no
file I/O: `il_rewrite/fileio.py` reads and writes rules files. Only
`il_rewrite/bn_adapter.py` and `il_rewrite/plugin.py` import `binaryninja`.
The optional z3 back end, `il_rewrite/smt.py`, sits outside the core and
imports `z3` only when it is first used; its tests are skipped when z3 is
not installed.

Run what CI runs (Python 3.10 to 3.13):

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

`python -m coverage report` fails when the line and branch coverage of
`il_rewrite/core` drops below 90% (`fail_under` in `pyproject.toml`).

Optional parts of the suite:

| Variable or package | Effect |
| --- | --- |
| `BN_INSTALL_DIR` | Points `tests/test_api_conformance.py` at a Binary Ninja installation (the directory that contains `python/binaryninja`). The usual install locations are also tried; without an installation the module is skipped. |
| `z3-solver` (`pip install z3-solver`) | Runs `tests/test_smt.py`, the z3 back end's tests; they are skipped without it. |

The suite covers the following:

* known-answer vectors and an independent reference for every operation;
* a lossless print/parse round trip for random expressions, patterns, rules
  and rules files;
* seeded fuzzing of every parser, the matcher and the engine (2000 or more
  iterations each) and of the equivalence checker (400 random rules);
* a soundness check that the full bundled rule set never changes the value of
  randomly generated, width-consistent expressions;
* the checker's verdicts on rules that are wrong only at some operand width;
* tests of the adapter and plugin against the fake API, and static checks of
  the engineering rules.

## License

`.github/workflows/release.yml` is an unmodified copy of the release workflow
from Vector 35's [sample_plugin](https://github.com/Vector35/sample_plugin),
and the test stand-in `tests/fake_binaryninja` repeats names and values of
Binary Ninja's public Python API
([binaryninja-api](https://github.com/Vector35/binaryninja-api)); both are
MIT-licensed by Vector 35 Inc., and their notices are in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). The optional z3 solver
([Z3Prover/z3](https://github.com/Z3Prover/z3), MIT License, Microsoft
Corporation) is not bundled; you install it yourself if you want SMT proofs.

MIT, see [LICENSE](LICENSE).
