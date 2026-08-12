import json
import os
import random
import subprocess
import sys
import time
import timeit
import uuid
from pathlib import Path
from subprocess import PIPE, Popen

import pytest
import requests
from clickhouse_connect import get_client


# ---------------------------------------------------------------------------
# dbt core v2 (Rust) support
#
# When DBT_CH_TEST_CORE_V2_BINARY is set to the path of a dbt core v2 binary
# (e.g. dbt-core-v2/target/debug/dbt-sa-cli), `dbt.tests.util.run_dbt` is
# replaced with a subprocess wrapper that shells out to that binary instead of
# invoking the Python dbtRunner in-process. Everything else in the test
# framework (project scaffolding, schema setup, `project.run_sql` assertions)
# still runs through the Python adapter, so tests exercise the dbt core v2
# engine for dbt commands while keeping their Python-side assertions.
#
# The subprocess relies on two invariants of dbt's own `project` fixture
# (dbt.tests.fixtures.project): the test chdirs into the generated project
# root, and DBT_PROFILES_DIR points at the generated profiles.yml.
#
# Results are re-hydrated from target/run_results.json into DbtCoreV2RunResult
# objects (.status / .message / .unique_id, plus a lazy .node hydrated from
# target/manifest.json into dbt's real Python node classes). get_manifest()
# is patched to hydrate dbt core v2's manifest.json the same way (v2 never
# writes partial_parse.msgpack). Out of scope: dbt event callbacks and
# Python-format log capture (run_dbt_and_capture returns the binary's
# stdout+stderr instead).
# ---------------------------------------------------------------------------

DBT_CORE_V2_BINARY = os.environ.get('DBT_CH_TEST_CORE_V2_BINARY', '')


class DbtCoreV2Artifact:
    """Duck-typed attribute wrapper over a dict from a dbt core v2 artifact."""

    def __init__(self, data):
        self._data = data
        self.__dict__.update(data)


class DbtCoreV2Manifest:
    """Stand-in for dbt's Manifest, hydrated from dbt core v2's manifest.json."""

    def __init__(self, nodes, sources):
        self.nodes = nodes
        self.sources = sources


class DbtCoreV2RunResult(DbtCoreV2Artifact):
    """Duck-typed stand-in for dbt's RunResult, built from run_results.json."""

    def __init__(self, data, project_root):
        super().__init__(data)
        self._project_root = project_root

    @property
    def node(self):
        manifest = _dbt_core_v2_get_manifest(self._project_root)
        return manifest.nodes[self._data['unique_id']]

    def __repr__(self):
        return f"DbtCoreV2RunResult({self._data.get('unique_id')}: {self._data.get('status')})"


class DbtCoreV2RunResults(list):
    """Python's run_dbt returns a RunExecutionResult that is both iterable and
    exposes the same list under a `.results` attribute; mirror that shape."""

    @property
    def results(self):
        return self


def _dbt_core_v2_hydrate_node(data):
    from dbt.contracts.graph.nodes import (
        AnalysisNode,
        GenericTestNode,
        HookNode,
        ModelNode,
        SeedNode,
        SingularTestNode,
        SnapshotNode,
    )

    resource_type = data.get('resource_type')
    node_class = {
        'model': ModelNode,
        'seed': SeedNode,
        'snapshot': SnapshotNode,
        'analysis': AnalysisNode,
        'operation': HookNode,
        'test': GenericTestNode if data.get('test_metadata') else SingularTestNode,
    }.get(resource_type)
    if node_class is not None:
        try:
            return node_class.from_dict(data)
        except Exception as e:
            sys.stderr.write(
                f"dbt core v2 manifest: could not hydrate {data.get('unique_id')} "
                f"into {node_class.__name__} ({e}); falling back to dict wrapper\n"
            )
    return DbtCoreV2Artifact(data)


def _dbt_core_v2_get_manifest(project_root):
    from dbt.contracts.graph.nodes import SourceDefinition

    path = os.path.join(str(project_root), 'target', 'manifest.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    nodes = {uid: _dbt_core_v2_hydrate_node(data) for uid, data in manifest.get('nodes', {}).items()}
    sources = {}
    for uid, data in manifest.get('sources', {}).items():
        try:
            sources[uid] = SourceDefinition.from_dict(data)
        except Exception:
            sources[uid] = DbtCoreV2Artifact(data)
    return DbtCoreV2Manifest(nodes, sources)


def _dbt_core_v2_load_catalog(project_root, start):
    catalog_path = Path(project_root) / 'target' / 'catalog.json'
    if not (catalog_path.exists() and catalog_path.stat().st_mtime >= start):
        return None
    with open(catalog_path) as f:
        data = json.load(f)
    try:
        from dbt.artifacts.schemas.catalog import CatalogArtifact

        return CatalogArtifact.from_dict(data)
    except Exception as e:
        sys.stderr.write(
            f"dbt core v2 catalog: could not hydrate CatalogArtifact ({e}); "
            f"falling back to dict wrapper\n"
        )
        return DbtCoreV2Artifact(data)


def _dbt_core_v2_invoke(args):
    # Python's dbtRunner tolerates non-string args (e.g. --limit 5); subprocess doesn't.
    args = [str(a) for a in args]
    # dbt core v2 dropped `docs generate` (dbt1705); `compile --write-catalog` produces the
    # catalog.json that Python's docs generate returned as a CatalogArtifact.
    is_docs_generate = args[:2] == ['docs', 'generate']
    if is_docs_generate:
        args = ['compile', '--write-catalog'] + args[2:]
    print(f"\n\nInvoking dbt core v2 with {args}")
    start = time.time()
    project_root = os.getcwd()
    proc = subprocess.run([DBT_CORE_V2_BINARY] + args, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    print(output)
    if is_docs_generate:
        return proc, output, _dbt_core_v2_load_catalog(project_root, start)
    results = None
    run_results_path = Path(project_root) / 'target' / 'run_results.json'
    if run_results_path.exists() and run_results_path.stat().st_mtime >= start:
        with open(run_results_path) as f:
            run_results = json.load(f)
        results = DbtCoreV2RunResults(
            DbtCoreV2RunResult(r, project_root) for r in run_results.get('results', [])
        )
    return proc, output, results


def _dbt_core_v2_run_dbt(args=None, expect_pass=True, callbacks=None):
    if args is None:
        args = ["run"]
    proc, output, results = _dbt_core_v2_invoke(args)
    if expect_pass is not None:
        success = proc.returncode == 0
        assert success == expect_pass, (
            f"dbt core v2 exit state did not match expected (rc={proc.returncode})\n{output}"
        )
    return results


def _dbt_core_v2_run_dbt_and_capture(args=None, expect_pass=True):
    if args is None:
        args = ["run"]
    proc, output, results = _dbt_core_v2_invoke(args)
    if expect_pass is not None:
        success = proc.returncode == 0
        assert success == expect_pass, (
            f"dbt core v2 exit state did not match expected (rc={proc.returncode})\n{output}"
        )
    return results, output


if DBT_CORE_V2_BINARY:
    import dbt.tests.util as _dbt_tests_util

    _dbt_tests_util.run_dbt = _dbt_core_v2_run_dbt
    _dbt_tests_util.run_dbt_and_capture = _dbt_core_v2_run_dbt_and_capture
    _dbt_tests_util.get_manifest = _dbt_core_v2_get_manifest


# Ensure that test users exist in environment
@pytest.fixture(scope="session", autouse=True)
def ch_test_users():

    def generate_random_string():
        return str(uuid.uuid4()).replace('-', '')[:10]

    test_users = [
        os.environ.setdefault(f'DBT_TEST_USER_{x}', f'dbt_test_user_{generate_random_string()}')
        for x in range(1, 4)
    ]
    yield test_users


@pytest.fixture(scope="session", autouse=True)
def ch_test_version():
    yield os.environ.get('DBT_CH_TEST_CH_VERSION', 'latest')


# This fixture is for customizing tests that need overrides in adapter
# repos. Example in dbt.tests.adapter.basic.test_base.
@pytest.fixture(scope="session")
def test_config(ch_test_users, ch_test_version):
    compose_file = f'{Path(__file__).parent}/docker-compose.yml'
    test_host = os.environ.get('DBT_CH_TEST_HOST', 'localhost')
    test_port = int(os.environ.get('DBT_CH_TEST_PORT', 8123))
    client_port = int(os.environ.get('DBT_CH_TEST_CLIENT_PORT', 0))
    test_driver = os.environ.get('DBT_CH_TEST_DRIVER', '').lower()
    if test_driver == '':
        test_driver = 'native' if test_port in (10900, 9000, 9440) else 'http'
    test_user = os.environ.get('DBT_CH_TEST_USER', 'default')
    test_password = os.environ.get('DBT_CH_TEST_PASSWORD', '')
    test_cluster = os.environ.get('DBT_CH_TEST_CLUSTER', '')
    test_db_engine = os.environ.get('DBT_CH_TEST_DB_ENGINE', '')
    test_secure = test_port in (8443, 9440)
    test_cluster_mode = os.environ.get('DBT_CH_TEST_CLUSTER_MODE', '').lower() in (
        '1',
        'true',
        'yes',
    )
    if ch_test_version.startswith('22.3'):
        os.environ['DBT_CH_TEST_SETTINGS'] = '22_3'

    docker = os.environ.get('DBT_CH_TEST_USE_DOCKER', '').lower() in ('1', 'true', 'yes')

    if docker:
        client_port = client_port or 10723
        test_port = 10900 if test_driver == 'native' else client_port
        try:
            run_cmd(['docker', 'compose', '-f', compose_file, 'down', '-v'])
            sys.stderr.write('Starting docker compose')
            os.environ['PROJECT_ROOT'] = '.'
            up_result = run_cmd(['docker', 'compose', '-f', compose_file, 'up', '-d'])
            if up_result[0]:
                raise Exception(f'Failed to start docker: {up_result[2]}')
            url = f"http://{test_host}:{client_port}"
            wait_until_responsive(timeout=30.0, pause=0.5, check=lambda: is_responsive(url))
        except Exception as e:
            raise Exception('Failed to run docker compose: {}', str(e)) from e
    elif not client_port:
        if test_driver == 'native':
            client_port = 8443 if test_port == 9440 else 8123
        else:
            client_port = test_port

    test_client = get_client(
        host=test_host,
        port=client_port,
        username=test_user,
        password=test_password,
        secure=test_secure,
    )
    cluster_clause = f'ON CLUSTER "{test_cluster}"' if test_cluster else ''
    for dbt_user in ch_test_users:
        cmd = f'CREATE USER IF NOT EXISTS %s {cluster_clause} IDENTIFIED WITH sha256_hash BY %s'
        test_client.command(
            cmd,
            (dbt_user, '5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8'),
        )
    # Make sure all system tables are available before starting tests
    test_client.command(f"SYSTEM FLUSH LOGS {cluster_clause}")
    yield {
        'driver': test_driver,
        'host': test_host,
        'port': test_port,
        'user': test_user,
        'password': test_password,
        'cluster': test_cluster,
        'db_engine': test_db_engine,
        'secure': test_secure,
        'cluster_mode': test_cluster_mode,
        'database': '',
    }

    if docker:
        try:
            run_cmd(['docker', 'compose', '-f', compose_file, 'down', '-v'])
        except Exception as e:
            raise Exception('Failed to run docker compose while cleaning up: {}', str(e)) from e
    else:
        for test_user in ch_test_users:
            test_client.command('DROP USER %s', (test_user,))


# The profile dictionary, used to write out profiles.yml
# dbt will supply a unique schema per test, so we do not specify 'schema' here
@pytest.fixture(scope="class")
def dbt_profile_target(test_config):
    custom_settings = {
        'distributed_ddl_task_timeout': 300,
        'input_format_skip_unknown_fields': 1,
    }

    # this setting is required for cloud tests until https://github.com/ClickHouse/ClickHouse/issues/63984 would be solved
    if os.environ.get('DBT_CH_TEST_CLOUD', '').lower() in ('1', 'true', 'yes'):
        custom_settings.update(
            {
                'enable_parallel_replicas': 0,
                # CRITICAL SETTINGS FOR CONSISTENCY
                'mutations_sync': 3,
                'replication_alter_partitions_sync': 2,
                'insert_quorum': 'auto',
                # DEDUPLICATION SETTINGS
                'insert_deduplicate': 1,
                # ADDITIONAL HELPFUL SETTINGS
                'max_replica_delay_for_distributed_queries': 10,
                'fallback_to_stale_replicas_for_distributed_queries': 0,
                'distributed_foreground_insert': 1,
            }
        )

    return {
        'type': 'clickhouse',
        'threads': 4,
        'driver': test_config['driver'],
        'host': test_config['host'],
        'user': test_config['user'],
        'password': test_config['password'],
        'port': test_config['port'],
        'cluster': test_config['cluster'],
        'database_engine': test_config['db_engine'],
        'cluster_mode': test_config['cluster_mode'],
        'secure': test_config['secure'],
        'check_exchange': False,
        'use_lw_deletes': True,
        'custom_settings': custom_settings,
    }


@pytest.fixture(scope="class")
def prefix():
    return f"dbt_clickhouse_{random.randint(1000, 9999)}"


@pytest.fixture(scope="class")
def unique_schema(request, prefix) -> str:
    test_file = request.module.__name__.split(".")[-1]
    return f"{prefix}_{test_file}_{int(time.time() * 1000)}"


def run_cmd(cmd):
    with Popen(cmd, stdout=PIPE, stderr=PIPE) as popen:
        stdout, stderr = popen.communicate()
        return popen.returncode, stdout, stderr


def is_responsive(url):
    try:
        response = requests.get(url)
        if response.status_code == 200:
            return True
    except requests.exceptions.ConnectionError:
        return False


def wait_until_responsive(check, timeout, pause, clock=timeit.default_timer):
    ref = clock()
    now = ref
    while (now - ref) < timeout:
        time.sleep(pause)
        if check():
            return
        now = clock()
    raise Exception("Timeout reached while waiting on service!")
