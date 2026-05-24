"""Standard editable slot types for structure-centric templates.

Slot types are named by the structural role they occupy, NOT by the
edit operation to be applied.  The generator decides what to do with
a slot; the template only says what the slot *is*.
"""

from __future__ import annotations

ARGUMENT_EXPR = "argument_expr"
RECEIVER_OBJECT = "receiver_object"
CALLEE_SELECTOR = "callee_selector"
RHS_EXPR = "rhs_expr"
IDENTIFIER_REF = "identifier_ref"
LITERAL_EXPR = "literal_expr"
COMPARATOR = "comparator"
BOOLEAN_CONNECTOR = "boolean_connector"
RETURN_EXPR = "return_expr"
THROW_EXPR = "throw_expr"
INDEX_EXPR = "index_expr"
LOOP_BOUND_EXPR = "loop_bound_expr"
DECLARATION_INIT_EXPR = "declaration_init_expr"
CONDITION_EXPR = "condition_expr"
FULL_STATEMENT = "full_statement"
TYPE_REFERENCE = "type_reference"
CONSTRUCTOR_ARGS = "constructor_args"

ALL_SLOT_TYPES: frozenset[str] = frozenset({
    ARGUMENT_EXPR,
    RECEIVER_OBJECT,
    CALLEE_SELECTOR,
    RHS_EXPR,
    IDENTIFIER_REF,
    LITERAL_EXPR,
    COMPARATOR,
    BOOLEAN_CONNECTOR,
    RETURN_EXPR,
    THROW_EXPR,
    INDEX_EXPR,
    LOOP_BOUND_EXPR,
    DECLARATION_INIT_EXPR,
    CONDITION_EXPR,
    FULL_STATEMENT,
    TYPE_REFERENCE,
    CONSTRUCTOR_ARGS,
})


SLOT_DESCRIPTIONS: dict[str, str] = {
    ARGUMENT_EXPR: "An argument expression passed to a method or constructor",
    RECEIVER_OBJECT: "The object a method is invoked on (e.g. 'obj' in obj.foo())",
    CALLEE_SELECTOR: "The method name being invoked (e.g. 'foo' in obj.foo())",
    RHS_EXPR: "Right-hand side of an assignment",
    IDENTIFIER_REF: "A variable or field reference",
    LITERAL_EXPR: "A literal value (number, string, boolean, null)",
    COMPARATOR: "A comparison operator (<, >, <=, >=, ==, !=)",
    BOOLEAN_CONNECTOR: "A boolean connector (&&, ||, !)",
    RETURN_EXPR: "The expression in a return statement",
    THROW_EXPR: "The expression in a throw statement",
    INDEX_EXPR: "An array index expression",
    LOOP_BOUND_EXPR: "A loop bound or termination expression",
    DECLARATION_INIT_EXPR: "Initializer expression in a variable declaration",
    CONDITION_EXPR: "The condition expression of an if/while/for",
    FULL_STATEMENT: "The entire statement (fallback for simple single-line statements)",
    TYPE_REFERENCE: "A type name in a declaration or cast",
    CONSTRUCTOR_ARGS: "Arguments to a constructor invocation",
}
