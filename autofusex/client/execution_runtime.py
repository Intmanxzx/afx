"""Query the explicitly registered execution interpreter without importing Torch."""
import json
import os
import subprocess


def facts(store, environment='local'):
    from autofusex.client.local_session import refresh
    # The registered environment is reconciled with the live one first: a
    # manifest frozen by an earlier, incomplete registration would otherwise
    # keep probing with a broken library path and report no devices.
    manifest=refresh(store) if environment=='local' else None
    if manifest is None:
        with store.connect() as db:
            row=db.execute("SELECT manifest FROM environments WHERE id=? AND state='ready'", (environment,)).fetchone()
        if not row:
            return None
        manifest=json.loads(row['manifest'])
    env=os.environ.copy();env.pop('PYTHONPATH',None);env.update(manifest['env'])
    from autofusex.client.installation import execution_env
    env = execution_env(env)
    script = ('import json,sys; from autofusex.execution.environment import collect; '
              'from autofusex.execution.scheduling.devices import device_inventory_info; '
              'print(json.dumps(dict(environment=collect(sys.argv[1]),inventory=device_inventory_info())))')
    result=subprocess.run([manifest['python'],'-c',script,str(store.home)],env=env,
                          capture_output=True,text=True,timeout=45,check=True)
    value=json.loads(result.stdout.splitlines()[-1])
    return value
