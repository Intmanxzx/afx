"""External-source preparation for the existing platform retest queue and receipts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from autofusex.client.artifacts import atomic
from autofusex.client.paths import retest_directory


def upload_items(task, output, environment):
    from autofusex.client.platform_transport import function_status
    spec = task['spec']
    features = spec.get('features', {})
    case = dict(case_key=task['case_key'], case_source='baize_torch', graph_fingerprint=spec['fingerprint'],
                shape_count=output.get('manifest', {}).get('shape_count', 1),
                is_dynamic=output.get('manifest', {}).get('dynamic', False),
                op_types=features.get('ops', []), dtypes=features.get('dtypes', []),
                features={'op_display':features.get('op_display', []), 'op_category':features.get('categories', [])},
                external_ref=spec['path'], spec=spec)
    items = []
    for result in output['results']:
        backend = result['backend']
        shapes = result['shape_results']
        diagnostics = json.loads(result.get('execution', {}).get('diagnostics', '{}'))
        failed = next((s for s in shapes if s.get('error_summary')), {})
        message = failed.get('error_summary') or result.get('error_summary', '')
        status, stage, _ = function_status(backend, result['status'],
            failed.get('error_stage') or result.get('error_stage', ''), message, diagnostics, failed.get('shape_index', -1))
        accuracy = None if status != 'pass' or backend == 'cpu' else ('fail' if result['status'] == 'fail' else 'pass')
        identity = str(uuid.uuid5(uuid.NAMESPACE_URL, str(task['task_id'])+':'+task['lease_id']+':'+backend))
        items.append(dict(exec_uuid=identity, case=case, backend=backend,
            npu_arch='' if backend=='cpu' else task['npu_arch'],
            env={k:str(v)[:64] for k,v in dict(python=environment.get('python'), torch=environment.get('torch'),
                torch_npu=environment.get('torch_npu'), cann=environment.get('cann'), afx=environment.get('package_version'),
                backend_version=environment.get('cann')).items() if v},
            function_status=status, fail_stage=stage, accuracy_status=accuracy, accuracy_ref='cpu' if accuracy else None,
            e2e_ns=max(1, sum(s.get('first_call_combined_ns',0) for s in shapes)),
            compile_ns=result.get('prepare_ns'), log_summary=message[:500] or None,
            log=diagnostics.get('error', '')[:64000] or None, detail=result, created_at=output['created_at'],
            shapes=[dict(function_status='pass' if s['correctness'] in {'pass','fail'} else status,
                         accuracy_status=s['correctness'] if s['correctness'] in {'pass','fail'} and backend!='cpu' else None,
                         e2e_ns=s.get('first_call_combined_ns')) for s in shapes]))
    return items


def synchronize(client, home, task, installed):
    from autofusex.client.retest_queue import reject_changed_task
    if reject_changed_task(client, task, installed):
        return
    directory = retest_directory(home)/('baize-'+str(task['task_id'])+'-'+task['lease_id'])
    directory.mkdir(exist_ok=True)
    result_path = directory/'result.json'
    if not result_path.exists():
        config = json.loads((Path(home)/'task.json').read_text())['execution']
        request = dict(task=task, device=client.devices[0], threads=config['resources'].get('compile_threads',1))
        atomic(directory/'request.json', request)
        from autofusex.execution.environment import runtime_environment
        env = runtime_environment(os.environ)
        # Source settings apply only to this child; backend routing remains owned by the selected backend.
        allowed = {'AUTOFUSE_FLAGS','AUTOFUSE_DFX_FLAGS','ASCEND_LAUNCH_BLOCKING','TORCHINDUCTOR_COMPILE_THREADS'}
        # Logging is execution policy, not a source-specific case setting.
        settings = {k: v for k, v in task['spec'].get('environment', {}).items()
                    if k != 'ASCEND_GLOBAL_LOG_LEVEL'}
        unsupported = set(settings)-allowed
        if unsupported:
            atomic(result_path, dict(error='Unsupported case environment: '+', '.join(sorted(unsupported))))
        else:
            env.update(settings)
            env['TORCHINDUCTOR_COMPILE_THREADS'] = str(request['threads'])
            from autofusex.contracts.configuration import quantity
            from autofusex.workloads.fuzz.scheduling.supervisor import _terminate_group
            with (directory/'execution.log').open('ab') as log:
                child = subprocess.Popen([sys.executable, '-m', 'autofusex.workloads.baize.replay', str(directory/'request.json')],
                                         env=env, stdout=log, stderr=log, start_new_session=True)
                try:
                    child.wait(timeout=quantity(config.get('timeout','120s')))
                except subprocess.TimeoutExpired:
                    atomic(result_path, dict(error='Baize execution timeout'))
                finally:
                    _terminate_group(child)
            if not result_path.exists():
                atomic(result_path, dict(error='Baize execution worker exited without a result'))
    output = json.loads(result_path.read_text())
    if 'created_at' not in output:
        output['created_at'] = time.time_ns()//1000000
        atomic(result_path, output)
    receipt = dict(request_key='baize-complete-'+str(task['task_id'])+'-'+task['lease_id'],
                   lease_id=task['lease_id'], installed=installed, exec_uuids=[])
    if output.get('error'):
        receipt['terminal_reason'] = output['error'][:500]
    else:
        upload_path = directory/'upload.json'
        if not upload_path.exists():
            env = client.identity()
            atomic(upload_path, dict(protocol_version=2, request_key='baize-upload-'+str(task['task_id'])+'-'+task['lease_id'],
                client=dict(machine_id=env.get('installation_id') or __import__('socket').gethostname(), npu_arch=task['npu_arch']),
                run=dict(run_uuid=task['run_uuid'], kind=task['run_kind']), items=upload_items(task,output,env)))
        body = json.loads(upload_path.read_text())
        response = client.api.call('POST','/api/client/executions',body)
        if any(r['status'] not in {'accepted','duplicate'} for r in response['results']):
            raise ValueError('Baize upload rejected: '+str(response['results']))
        receipt['exec_uuids'] = [i['exec_uuid'] for i in body['items']]
    if not reject_changed_task(client, task, installed):
        client.api.call('POST','/api/client/retests/'+str(task['task_id'])+'/complete',receipt)
