import json


def test_public_fuzz_commands_are_flat(capsys):
    from autofusex.workloads.fuzz.cli import main

    assert main(['seed', '--random-seed', '7', '--targets', 'aten.relu.default']) == 0
    seed = capsys.readouterr().out.strip()
    assert seed.startswith('A')

    assert main(['inspect', seed]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected['targets'] == ['aten.relu.default']


def test_legacy_seed_preview_remains_on_original_path(capsys, monkeypatch):
    from autofusex.workloads.fuzz.cli import main
    from types import SimpleNamespace
    import autofusex.workloads.fuzz.generation as generation

    monkeypatch.setattr(generation, 'materialize', lambda token: SimpleNamespace(
        spec=SimpleNamespace(seed=SimpleNamespace(short='E0', __str__=lambda self: 'legacy'), shape_samples=[()])))
    monkeypatch.setattr(generation, 'workload_id', lambda bundle: 'workload')
    monkeypatch.setattr(generation, 'content_manifest', lambda bundle: {})

    # The legacy `seed TOKEN` command is still the E/F preview command.
    assert main(['seed', 'E0F8A5E5JE7A4QBAOWXZCIT10YY']) == 0
    assert json.loads(capsys.readouterr().out)['preview'] is True


def test_experimental_ab_prefix_remains_only_a_compatibility_alias(capsys):
    from autofusex.workloads.fuzz.cli import main

    assert main(['ab', 'seed', '--random-seed', '7']) == 0
    assert capsys.readouterr().out.startswith('A')
