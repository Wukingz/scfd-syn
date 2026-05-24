from scfd_syn.policy import OperatorRouter, default_pattern_generation_policy


def test_if_condition_only_gets_condition_operators():
    router = OperatorRouter(policy=default_pattern_generation_policy())
    routed = router.compatible_operators("if_condition", context={"source_line": "if (a > b && enabled) {"})
    ids = {item.operator.operator_id for item in routed}

    assert "M3.boundary_condition_change" in ids
    assert "M3.argument_substitution" not in ids


def test_method_call_does_not_get_boundary_operator():
    router = OperatorRouter(policy=default_pattern_generation_policy())
    routed = router.compatible_operators("method_call", context={"source_line": "client.send(msg, timeout);"})
    ids = {item.operator.operator_id for item in routed}

    assert "M3.argument_substitution" in ids
    assert "M3.boundary_condition_change" not in ids


def test_disabled_pattern_has_no_operator():
    router = OperatorRouter(policy=default_pattern_generation_policy())

    assert router.select_operator("other.generated_artifact", context={"source_line": "yyVal = x;"}) is None


def test_inapplicable_operator_is_skipped():
    router = OperatorRouter(policy=default_pattern_generation_policy())
    routed = router.compatible_operators("if_condition", context={"source_line": "if (enabled) {"})
    ids = {item.operator.operator_id for item in routed}

    assert "M1.condition_clause_drop" not in ids
