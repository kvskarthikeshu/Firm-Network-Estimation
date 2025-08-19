def test_imports():
    import importlib
    assert importlib.import_module("firm_sim")
    assert importlib.import_module("estimators")
