from autofusex.workloads.fuzz.scheduling.split import SplitCoordinator


class Adapter:
    name = 'test-backend'
    class capabilities:
        independent_compile = True
        transferable_compilation = True

    def export_compiled(self, prepared, directory):
        (directory / 'compiled.bin').write_text(str(prepared))
        return {'file': 'compiled.bin', 'kind': 'test-artifact'}

    def load_compiled(self, artifact, directory):
        return (directory + '/' + artifact['file'])

    def compiled_artifact_kind(self):
        return 'test-artifact'


def test_split_publish_consume_cleanup(tmp_path):
    c = SplitCoordinator(tmp_path / 'queue.sqlite', tmp_path / 'artifacts', max_items=2)
    metadata = c.publish(Adapter(), 'case-a', {'case_id': 'a'})
    item = c.consume(Adapter(), 'consumer')
    assert item[1]['case_id'] == 'a'
    assert item[2].endswith('/compiled.bin')
    c.complete(item[0], 'consumer', item[1])
    assert not (tmp_path / 'artifacts' / metadata['token']).exists()


def test_recover_removes_orphan_artifacts(tmp_path):
    c = SplitCoordinator(tmp_path / 'queue.sqlite', tmp_path / 'artifacts', max_items=2)
    orphan = tmp_path / 'artifacts' / 'orphan'
    orphan.mkdir()
    assert c.recover() == 1
    assert not orphan.exists()


def test_consume_loader_failure_keeps_artifact_for_retry(tmp_path):
    c = SplitCoordinator(tmp_path / 'queue.sqlite', tmp_path / 'artifacts', max_items=2)
    metadata = c.publish(Adapter(), 'case-a', {'case_id': 'a'})

    class Broken(Adapter):
        def load_compiled(self, artifact, directory):
            raise RuntimeError('transient loader failure')

    try:
        c.consume(Broken(), 'consumer')
    except RuntimeError:
        pass
    else:
        raise AssertionError('expected loader failure')
    assert (tmp_path / 'artifacts' / metadata['token'] / 'compiled.bin').exists()
    assert c.queue.size() == 1
    assert c.queue.metadata()[0]['token'] == metadata['token']
