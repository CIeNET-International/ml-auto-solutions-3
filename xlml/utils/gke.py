"""Utilities for GKE."""

import base64
import concurrent.futures
import dataclasses
import datetime
import enum
import logging
import re
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

from airflow.decorators import task, task_group
from airflow.exceptions import AirflowFailException
from airflow.models.baseoperator import chain
import google.auth
import google.auth.transport.requests
from google.cloud import compute_v1
from google.cloud import container_v1
import kubernetes
import urllib3

from xlml.apis import gcp_config, test_config
from xlml.utils import composer


class PodsNotReadyError(Exception):
  """Exception raised when pods are not ready within the expected timeout."""

  def __init__(self, message):
    super().__init__(message)


class WorkloadKind(enum.Enum):
  """Kubernetes workload resource kinds."""

  JOB = "Job"
  JOBSET = "JobSet"


def get_authenticated_client(
    project_name: str, region: str, cluster_name: str
) -> kubernetes.client.ApiClient:
  container_client = container_v1.ClusterManagerClient()
  cluster_path = (
      f"projects/{project_name}/locations/{region}/clusters/{cluster_name}"
  )
  response = container_client.get_cluster(name=cluster_path)
  creds, _ = google.auth.default()
  auth_req = google.auth.transport.requests.Request()
  creds.refresh(auth_req)
  configuration = kubernetes.client.Configuration()
  configuration.host = f"https://{response.endpoint}"

  ca_cert_content = base64.b64decode(
      response.master_auth.cluster_ca_certificate
  )
  with tempfile.NamedTemporaryFile(delete=False) as ca_cert:
    ca_cert.write(ca_cert_content)
    configuration.ssl_ca_cert = ca_cert.name
  configuration.api_key_prefix["authorization"] = "Bearer"
  configuration.api_key["authorization"] = creds.token

  return kubernetes.client.ApiClient(configuration)


def get_core_api_client(
    project_id: str, region: str, cluster_name: str
) -> kubernetes.client.CoreV1Api:
  """Create a core API client for the given cluster."""
  client = get_authenticated_client(project_id, region, cluster_name)
  core_api = kubernetes.client.CoreV1Api(client)
  logging.info(
      "Successfully initialized k8s core API client from cluster response."
  )
  return core_api


def list_workload_pods(
    core_api: kubernetes.client.CoreV1Api,
    workload_id: str,
    use_pathways: bool,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> kubernetes.client.V1PodList:
  """List pods belonging to the active Job(s) for the given workload."""
  logging.info(
      f"Getting pods for workload_id: {workload_id} in namespace: {namespace}"
  )
  batch_api = kubernetes.client.BatchV1Api(core_api.api_client)
  jobs = list_workload_jobs(
      batch_api,
      workload_id,
      use_pathways=use_pathways,
      workload_kind=workload_kind,
      namespace=namespace,
  )
  return list_job_pods(core_api, jobs, namespace=namespace)


def list_job_pods(
    core_api: kubernetes.client.CoreV1Api,
    jobs: list[kubernetes.client.V1Job],
    namespace: str = "default",
) -> kubernetes.client.V1PodList:
  """Lists the pods of the given Jobs."""
  if not jobs:
    return kubernetes.client.V1PodList(items=[])

  job_names = ",".join(job.metadata.name for job in jobs)
  return core_api.list_namespaced_pod(
      namespace=namespace,
      label_selector=f"job-name in ({job_names})",
  )


def list_workload_jobs(
    batch_api: kubernetes.client.BatchV1Api,
    workload_id: str,
    use_pathways: bool,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> list[kubernetes.client.V1Job]:
  """List the active Kubernetes Job objects for a given workload."""
  logging.info(
      f"Listing jobs for workload_id: {workload_id} in namespace: {namespace}"
  )
  try:
    match workload_kind:
      case WorkloadKind.JOB:
        job = batch_api.read_namespaced_job(
            name=workload_id, namespace=namespace
        )
        jobs = [job]
      case WorkloadKind.JOBSET:
        label_selector = f"jobset.sigs.k8s.io/jobset-name={workload_id}"
        if use_pathways:
          label_selector += (
              ",jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
          )
        jobs = batch_api.list_namespaced_job(
            label_selector=label_selector,
            namespace=namespace,
        ).items
      case _:
        raise ValueError(f"Unsupported workload_kind: {workload_kind}")
  except kubernetes.client.exceptions.ApiException as e:
    logging.info(f"Could not get Kubernetes Job for {workload_id}: {e}")
    return []

  return [job for job in jobs if not job.metadata.deletion_timestamp]


def get_workload_jobset(
    custom_api: kubernetes.client.CustomObjectsApi,
    workload_id: str,
    namespace: str = "default",
) -> Optional[Dict[str, Any]]:
  """Get the Kubernetes JobSet CRD object for a given workload."""
  try:
    return custom_api.get_namespaced_custom_object(
        group="jobset.x-k8s.io",
        version="v1alpha2",
        namespace=namespace,
        plural="jobsets",
        name=workload_id,
    )
  except kubernetes.client.exceptions.ApiException as e:
    logging.info(f"Could not read JobSet {workload_id}: {e}")
    return None


def list_jobset_jobs(
    batch_api: kubernetes.client.BatchV1Api,
    jobset: Dict[str, Any],
    use_pathways: bool,
) -> list[kubernetes.client.V1Job]:
  """Returns the Jobs of the JobSet that are not being deleted.

  They are selected by the UID of the JobSet, which its controller labels them
  with, and with `use_pathways`, only those of the Pathways head are returned.
  """
  metadata = jobset["metadata"]
  label_selector = f"jobset.sigs.k8s.io/jobset-uid={metadata['uid']}"
  if use_pathways:
    label_selector += ",jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
  try:
    jobs = batch_api.list_namespaced_job(
        namespace=metadata["namespace"], label_selector=label_selector
    ).items
  except kubernetes.client.exceptions.ApiException as e:
    logging.info(f"Could not list the Jobs of JobSet {metadata['name']}: {e}")
    return []
  return [job for job in jobs if not job.metadata.deletion_timestamp]


@dataclasses.dataclass
class WorkloadStatus:
  """Whether a workload has started, finished or failed, per one part of it."""

  started: bool
  finished: bool
  failed: bool


def get_jobset_status(
    jobset: Dict[str, Any], use_pathways: bool
) -> WorkloadStatus:
  """Returns the status of the JobSet.

  The JobSet has started once all of its Jobs are ready or have succeeded, and
  has finished once it has the Completed condition or all of its Jobs have
  succeeded. With `use_pathways`, only the Pathways head counts, as its workers
  keep serving it until the JobSet ends. The JobSet has failed once it has the
  Failed condition, e.g. after running out of restarts; until then, it recreates
  its Jobs when one of them fails.
  """
  status = jobset.get("status", {})
  replicas = {
      rj.get("name"): rj.get("replicas", 1)
      for rj in jobset.get("spec", {}).get("replicatedJobs", [])
      if not use_pathways or rj.get("name") == "pathways-head"
  }
  # The status only covers the current Jobs: a Job is ready once all of its
  # pods are ready or completed.
  job_statuses = [
      s
      for s in status.get("replicatedJobsStatus", [])
      if s.get("name") in replicas
  ]
  expected = sum(replicas.values())
  ready = sum(s.get("ready", 0) for s in job_statuses)
  succeeded = sum(s.get("succeeded", 0) for s in job_statuses)
  conditions = {
      c.get("type")
      for c in status.get("conditions", [])
      if c.get("status") == "True"
  }
  logging.info(
      f"JobSet {jobset['metadata']['name']}: {ready} of {expected} Job(s)"
      f" ready, {succeeded} succeeded, {status.get('restarts', 0)} restart(s)."
  )
  all_succeeded = expected > 0 and succeeded >= expected
  return WorkloadStatus(
      started=expected > 0 and ready + succeeded >= expected,
      finished="Completed" in conditions or all_succeeded,
      failed="Failed" in conditions,
  )


def get_job_status(
    jobs: list[kubernetes.client.V1Job],
) -> Optional[WorkloadStatus]:
  """Returns the status of the given Jobs together, or None if there are none.

  A Job has started once all the pods it runs at a time are ready or have
  succeeded, has finished once it has the Complete condition, and has failed
  once it has the Failed condition, e.g. after running out of retries. The Jobs
  have started or finished once all of them have, and have failed once any of
  them has.
  """
  if not jobs:
    return None
  started, finished, failed = [], [], []
  for job in jobs:
    spec, status = job.spec, job.status
    # A Job runs `parallelism` pods at a time, but no more than `completions`.
    expected = min(spec.parallelism, spec.completions or spec.parallelism)
    ready = status.ready or 0
    succeeded = status.succeeded or 0
    conditions = {c.type for c in status.conditions or [] if c.status == "True"}
    logging.info(
        f"Job {job.metadata.name}: {ready} of {expected} pod(s) ready,"
        f" {succeeded} succeeded, {status.failed or 0} failed."
    )
    started.append(ready + succeeded >= expected)
    finished.append("Complete" in conditions)
    failed.append("Failed" in conditions)
  return WorkloadStatus(
      started=all(started), finished=all(finished), failed=any(failed)
  )


def get_pods_status(
    pods: kubernetes.client.V1PodList,
) -> Optional[WorkloadStatus]:
  """Returns the status of the given pods together, or None if there are none.

  Pods being deleted are left out, as they are left over from a previous
  attempt, and so are Failed pods for started and finished, as their Job or
  JobSet replaces them or fails, which its own status tells. The pods have
  started once all the others are Running or Succeeded, have finished once all
  the others are Succeeded, and have failed once any of them is Failed.
  """
  phases = [
      pod.status.phase
      for pod in pods.items
      if not pod.metadata.deletion_timestamp
  ]
  if not phases:
    return None
  other_phases = set(phases) - {"Failed"}
  return WorkloadStatus(
      started=bool(other_phases) and other_phases <= {"Running", "Succeeded"},
      finished=other_phases == {"Succeeded"},
      failed="Failed" in phases,
  )


def print_container_logs(
    core_api: kubernetes.client.CoreV1Api,
    namespace: str,
    pod_name: str,
    container_name: str,
) -> None:
  """Prints the full logs of a single container."""
  try:
    # `tail_lines` is intentionally omitted so that the whole log is returned.
    # `_preload_content=False` streams the logs instead of buffering the whole
    # response in memory. It returns the raw `urllib3.HTTPResponse`, which
    # yields one `bytes` line per iteration, hence the decoding below.
    response = core_api.read_namespaced_pod_log(
        name=pod_name,
        namespace=namespace,
        container=container_name,
        _preload_content=False,
    )
  except (
      kubernetes.client.exceptions.ApiException,
      # The Kubernetes client only converts SSL errors into `ApiException`, so
      # connection errors surface as raw urllib3 errors.
      urllib3.exceptions.HTTPError,
  ) as e:
    logging.warning(
        "Could not retrieve logs for pod %s, container %s: %s",
        pod_name,
        container_name,
        e,
    )
    return

  logging.info(
      "--- Logs for pod %s, container %s ---", pod_name, container_name
  )
  try:
    for line in response:
      logging.info(line.decode("utf-8", "replace").rstrip("\n"))
  except urllib3.exceptions.HTTPError as e:
    logging.warning(
        "Log stream of pod %s, container %s was interrupted: %s",
        pod_name,
        container_name,
        e,
    )
  finally:
    # The connection is not returned to the pool automatically when the
    # response is streamed.
    response.release_conn()


def print_pod_logs(
    core_api: kubernetes.client.CoreV1Api,
    pod: kubernetes.client.V1Pod,
) -> None:
  """Prints the full logs of all containers in a pod."""
  containers = pod.spec.containers if pod.spec else None
  if not containers:
    logging.warning("No containers found for pod %s.", pod.metadata.name)
    return

  for container in containers:
    print_container_logs(
        core_api,
        namespace=pod.metadata.namespace,
        pod_name=pod.metadata.name,
        container_name=container.name,
    )


def log_workload_pod_statuses(
    workload_id: str, pods: kubernetes.client.V1PodList
) -> None:
  """Logs the status of each retrieved pod and its containers."""
  if not pods or not pods.items:
    return

  logging.info(f"{f' Pod Statuses for Workload {workload_id} ':-^80}")
  for pod in pods.items:
    logging.info(f"Pod: {pod.metadata.name}, Status: {pod.status.phase}")
    if not pod.status.container_statuses:
      continue
    for container_status in pod.status.container_statuses:
      match container_status.state:
        case state if state.waiting:
          w = state.waiting
          logging.warning(
              f"  Container '{container_status.name}' WAITING. "
              f"Reason: {w.reason}. Message: {w.message}"
          )
        case state if state.terminated:
          t = state.terminated
          logging.error(
              f"  Container '{container_status.name}' TERMINATED. "
              f"Reason: {t.reason}. Exit Code: {t.exit_code}"
          )
  logging.info("-" * 80)


@dataclasses.dataclass
class WorkloadState:
  """The pods of a workload bucketed by phase, collected in a single pass."""

  pending: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  running: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  unknown: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  failed: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  succeeded: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )


def collect_pod_state(pods: kubernetes.client.V1PodList) -> WorkloadState:
  """Buckets the pods by phase."""
  state = WorkloadState()
  buckets = {
      "Pending": state.pending,
      "Running": state.running,
      "Unknown": state.unknown,
      "Failed": state.failed,
      "Succeeded": state.succeeded,
  }
  for pod in pods.items:
    # A phase outside the five Kubernetes defines is treated as Unknown.
    buckets.get(pod.status.phase, state.unknown).append(pod)
  return state


LOGGING_URL_FORMAT = (
    "https://console.cloud.google.com/logs/viewer"
    "?project={project}&resource=k8s_container"
    "&minLogLevel=0&expandAll=false"
    "&customFacets=&limitCustomFacetWidth=true"
    "&filters=text:job-name%3D{workload_id}"
)


@task.sensor(poke_interval=60, timeout=7200, mode="reschedule")
def wait_for_workload_start(
    workload_id: str,
    project_id: str,
    region: str,
    cluster_name: str,
    use_pathways: bool,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> bool:
  """Wait for workload to start running.

  The workload is judged by its JobSet (for a JobSet workload), its Jobs and
  their pods, see `get_jobset_status`, `get_job_status` and `get_pods_status`.
  It has started once each of them that exists has, and has failed once the
  JobSet, or the Job of a Job workload, has. Failed pods, and failed Jobs of a
  JobSet, are only logged, as their Job or JobSet recreates them or fails.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  batch_api = kubernetes.client.BatchV1Api(core_api.api_client)
  jobset = None
  if workload_kind == WorkloadKind.JOBSET:
    jobset = get_workload_jobset(
        kubernetes.client.CustomObjectsApi(core_api.api_client),
        workload_id,
        namespace=namespace,
    )
    jobs = list_jobset_jobs(batch_api, jobset, use_pathways) if jobset else []
  else:
    jobs = list_workload_jobs(
        batch_api,
        workload_id,
        use_pathways=use_pathways,
        workload_kind=workload_kind,
        namespace=namespace,
    )
  pods = list_job_pods(core_api, jobs, namespace=namespace)
  log_workload_pod_statuses(workload_id, pods)
  jobset_status = get_jobset_status(jobset, use_pathways) if jobset else None
  job_status = get_job_status(jobs)
  pods_status = get_pods_status(pods)
  # The workload itself is its JobSet, or its Job for a Job workload.
  workload_status = (
      jobset_status if workload_kind == WorkloadKind.JOBSET else job_status
  )
  if not workload_status:
    logging.info(
        f"Waiting for {workload_kind.value} {workload_id} to be created."
    )
    return False
  if workload_status.failed:
    for pod in collect_pod_state(pods).failed:
      print_pod_logs(core_api, pod)
    url = LOGGING_URL_FORMAT.format(
        project=project_id,
        region=region,
        cluster=cluster_name,
        namespace=namespace,
        workload_id=workload_id,
    )
    raise AirflowFailException(
        f"Workload {workload_id} {workload_kind.value} failed during startup."
        f" Link to logs: {url}"
    )
  statuses = (jobset_status, job_status, pods_status)
  if not all(status.started for status in statuses if status):
    logging.info(f"Waiting for workload {workload_id} to start.")
    return False

  logging.info("All pod(s) phase are ready to run.")
  return True


@task.sensor(poke_interval=60, timeout=18000, mode="reschedule")
def wait_for_workload_completion(
    workload_id: str,
    project_id: str,
    region: str,
    cluster_name: str,
    use_pathways: bool,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> bool:
  """Wait for workload to finish successfully.

  The workload is judged by its JobSet (for a JobSet workload), its Jobs and
  their pods, see `get_jobset_status`, `get_job_status` and `get_pods_status`.
  It has finished once each of them that exists has, and has failed once the
  JobSet, or the Job of a Job workload, has. Failed pods, and failed Jobs of a
  JobSet, are only logged, as their Job or JobSet recreates them or fails, e.g.
  after a node-interruption test deleted a node.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  batch_api = kubernetes.client.BatchV1Api(core_api.api_client)
  jobset = None
  if workload_kind == WorkloadKind.JOBSET:
    jobset = get_workload_jobset(
        kubernetes.client.CustomObjectsApi(core_api.api_client),
        workload_id,
        namespace=namespace,
    )
    jobs = list_jobset_jobs(batch_api, jobset, use_pathways) if jobset else []
  else:
    jobs = list_workload_jobs(
        batch_api,
        workload_id,
        use_pathways=use_pathways,
        workload_kind=workload_kind,
        namespace=namespace,
    )
  pods = list_job_pods(core_api, jobs, namespace=namespace)
  log_workload_pod_statuses(workload_id, pods)
  jobset_status = get_jobset_status(jobset, use_pathways) if jobset else None
  job_status = get_job_status(jobs)
  pods_status = get_pods_status(pods)
  # The link is the same whatever state the workload is in.
  url = LOGGING_URL_FORMAT.format(
      project=project_id,
      region=region,
      cluster=cluster_name,
      namespace=namespace,
      workload_id=workload_id,
  )
  # The workload itself is its JobSet, or its Job for a Job workload.
  workload_status = (
      jobset_status if workload_kind == WorkloadKind.JOBSET else job_status
  )
  if not workload_status:
    logging.info(f"{workload_kind.value} {workload_id} not found.")
    return False
  if workload_status.failed:
    for pod in collect_pod_state(pods).failed:
      print_pod_logs(core_api, pod)
    raise AirflowFailException(
        f"Workload {workload_id} {workload_kind.value} failed. Logs: {url}"
    )
  statuses = (jobset_status, job_status, pods_status)
  if not all(status.finished for status in statuses if status):
    logging.info(f"Waiting for workload {workload_id} to finish. Logs: {url}")
    return False

  for pod in collect_pod_state(pods).succeeded:
    print_pod_logs(core_api, pod)
  logging.info(
      f"Workload {workload_id} {workload_kind.value} completed successfully."
  )
  return True


@task_group
def run_job(
    body: Dict[str, Any],
    gcp: gcp_config.GCPConfig,
    gke_test_config: test_config.GpuGkeTest,
    cluster_name: str,
    job_create_timeout: datetime.timedelta,
    task_owner: str,
    gcs_location: str = "",
):
  """Run a batch job directly on a GKE cluster.

  Args:
    body: Dict that defines a Kubernetes `Job`.
    gcp: GCP config with the project name and zone of the GKE cluster.
    gke_test_config: Test config with the accelerator information of the GKE
      cluster.
    cluster_name: Name of the GCP cluster.
    job_create_timeout: Amount of time to wait for all pods to become active.
    task_owner: Task owner username or link.
    gcs_location: GCS path for all artifacts of the test.
  """

  @task
  def deploy_job(gcs_location):
    # Log required info for XLML PLX Dashboard
    composer.log_metadata_for_xlml_dashboard({
        "cluster_project": gcp.project_name,
        "zone": gcp.zone,
        "dataset_name": gcp.dataset_name.value,
        "composer_project": gcp.composer_project,
        "dataset_project": gcp.dataset_project,
        "cluster_name": cluster_name,
        "accelerator_type": gke_test_config.accelerator.machine_type,
    })

    body["spec"]["template"]["spec"]["containers"][0]["env"].append(
        {"name": "GCS_OUTPUT", "value": gcs_location}
    )
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    jobs_client = kubernetes.client.BatchV1Api(client)

    resp = jobs_client.create_namespaced_job(namespace="default", body=body)

    logging.info(f"response: {resp}")

    return resp.metadata.name

  @task.sensor(
      poke_interval=60,
      timeout=job_create_timeout.total_seconds(),
      mode="reschedule",
  )
  def wait_all_pods_ready(name: str):
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    batch_api = kubernetes.client.BatchV1Api(client)
    job = batch_api.read_namespaced_job(namespace="default", name=name)

    # TODO(wcromar): Handle other conditions (e.g. unschedulablility)
    logging.info(f"Job status: {job.status}")
    if job.status.failed:
      raise RuntimeError(f"Job has {job.status.failed} failed pods.")

    core_api = kubernetes.client.CoreV1Api(client)
    pod_label_selector = f"batch.kubernetes.io/job-name={name}"
    pods = core_api.list_namespaced_pod(
        namespace="default", label_selector=pod_label_selector
    )

    if len(pods.items) != body["spec"]["parallelism"]:
      logging.info("Waiting for all pods to be created...")
      return False

    return True

  @task(retries=6)
  def stream_logs(name: str):
    def _watch_pod(name, namespace) -> Optional[int]:
      logs_watcher = kubernetes.watch.Watch()

      logging.info(f"Waiting for pod {name} to start...")
      pod_watcher = kubernetes.watch.Watch()
      for event in pod_watcher.stream(
          core_api.list_namespaced_pod,
          namespace,
          field_selector=f"metadata.name={name}",
      ):
        status = event["object"].status
        logging.info(
            f'Pod {event["object"].metadata.name} status: {status.phase}'
        )
        if status.phase != "Pending":
          break

      logging.info(f"Streaming pod logs for {name}...")
      for line in logs_watcher.stream(
          core_api.read_namespaced_pod_log,
          name,
          namespace,
          _request_timeout=3600,
      ):
        logging.info(f"{name}] {line}")

      logging.warning(f"Lost logs stream for {name}.")

      pod = core_api.read_namespaced_pod(namespace="default", name=name)
      if pod.status.container_statuses:
        container_status = pod.status.container_statuses[0]
        if pod.status.container_statuses[0].state.terminated:
          exit_code = container_status.state.terminated.exit_code
          if exit_code:
            logging.error(f"Pod {name} had non-zero exit code {exit_code}")

          return exit_code

      logging.warning(f"Unknown status for pod {name}")
      return None

    # We need to re-authenticate if the stream_logs fail. This can happen when
    # the job runs for too long and the credential expire.
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    core_api = kubernetes.client.CoreV1Api(client)
    pod_label_selector = f"batch.kubernetes.io/job-name={name}"
    pods = core_api.list_namespaced_pod(
        namespace="default", label_selector=pod_label_selector
    )
    # TODO(piz): Use time.sleep may not be a good solution here. However, I
    # expect resources are all ready in wait_all_pods_ready stage. This just in
    # case authentication takes time. Check with Will for better solutions.
    time.sleep(30)
    if len(pods.items) != body["spec"]["parallelism"]:
      logging.info("Waiting for all pods to be re-connected...")
      raise PodsNotReadyError("pods are not ready after refreshing credential.")

    with concurrent.futures.ThreadPoolExecutor() as executor:
      futures = []
      for pod in pods.items:
        f = executor.submit(
            _watch_pod, pod.metadata.name, pod.metadata.namespace
        )
        futures.append(f)

      # Wait for pods to complete, and exit with the first non-zero exit code.
      for f in concurrent.futures.as_completed(futures):
        try:
          # TODO(piz/wcromar): it looks like there is a delay between
          # as_completed and update of f.result(). exit_code can be None even
          # task is complete.
          exit_code = f.result()
        except kubernetes.client.ApiException as e:
          logging.error("Kubernetes error. Retrying...", exc_info=e)
          exit_code = None

        # Retry if status is unknown
        if exit_code is None:
          raise RuntimeError("unknown exit code")
        if exit_code:
          raise RuntimeError("Non-zero exit code")

  name = deploy_job.override(owner=task_owner)(gcs_location)
  chain(wait_all_pods_ready(name), stream_logs(name))


def zone_to_region(zone: str) -> str:
  zone_terms = zone.split("-")
  return zone_terms[0] + "-" + zone_terms[1]


# Compute Engine zones look like `europe-west4-b`; regions like `europe-west4`.
_ZONE_PATTERN = re.compile(r"^[a-z]+-[a-z]+\d+-[a-z]$")


def is_zone(location: str) -> bool:
  """Whether `location` is a Compute Engine zone (rather than a region)."""
  return bool(location) and _ZONE_PATTERN.match(location) is not None


@task.sensor(poke_interval=3, timeout=3600, mode="reschedule")
def wait_for_workload_reach_step(
    project_id: str,
    region: str,
    cluster_name: str,
    workload_id: str,
    expect_reach_to_step: str,
    namespace: str = "default",
) -> bool:
  """
  Watch any given training pod, check the given step is already reach before
  deleting a node
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  pods = list_workload_pods(
      core_api,
      workload_id,
      use_pathways=False,
      workload_kind=WorkloadKind.JOBSET,
      namespace=namespace,
  )

  if not pods.items:
    logging.info("No pods found for workload selector: %s.", workload_id)
    return False

  states = collect_pod_state(pods)

  # Report a dead pod before waiting on the others: a Pending peer must not
  # keep the sensor polling until its timeout when the workload has already
  # failed.
  if states.failed:
    # Don't keep retrying if the pod has failed
    raise AirflowFailException(
        f"Bad pod phase: Failed ({len(states.failed)} of {len(pods.items)}"
        " pod(s))"
    )
  if states.unknown:
    raise RuntimeError(f"Bad pod phase: {states.unknown[0].status.phase}")

  if states.pending:
    logging.info("Some of the pods is still pending. Waiting to start")
    return False

  if len(states.running) == len(pods.items):
    # Pick last one running pod
    pod = states.running[-1]
    current_step = _latest_completed_step(core_api, pod)
    if current_step is not None and current_step >= int(expect_reach_to_step):
      logging.info(
          "Reached to the expected step %s. Current step is %s.",
          expect_reach_to_step,
          current_step,
      )
      return True

  logging.info("Waiting for reaching expected step %s.", expect_reach_to_step)

  return False


# Trailing log lines scanned for the latest `completed step:` marker on each
# poll. MaxText logs one marker per step, so this spans the chatty stretches
# around checkpoint saves; the full log is only read if the tail has none.
STEP_LOG_TAIL_LINES = 1000
_COMPLETED_STEP_PATTERN = re.compile(r"completed step: (\d+)")


def _latest_completed_step(
    core_api: kubernetes.client.CoreV1Api, pod: kubernetes.client.V1Pod
) -> Optional[int]:
  """Returns the last step `pod` logged as completed, or None if none yet.

  The sensor polls every few seconds, so this reads only the tail of the log
  rather than the whole log each time, falling back to the full log when the
  tail holds no step marker.
  """
  for tail_lines in (STEP_LOG_TAIL_LINES, None):
    log_kwargs = {} if tail_lines is None else {"tail_lines": tail_lines}
    logs = core_api.read_namespaced_pod_log(
        name=pod.metadata.name, namespace=pod.metadata.namespace, **log_kwargs
    )
    completed_step_matches = _COMPLETED_STEP_PATTERN.findall(logs)
    if completed_step_matches:
      return int(completed_step_matches[-1])
  return None


# Workload pod names are `<workload>-slice-job-<slice>-<index>-<hash>` on XPK
# and `<workload>-main-job-<slice>-<index>-<hash>` on gcluster.
_WORKLOAD_POD_NAME_PATTERN = re.compile(r"-(?:slice|main)-job-(\d+)-(\d+)-\w+")


def extract_numbers(pod_name: str) -> Tuple[int, int]:
  """Extract slice and pod numbers from pod name."""
  match = _WORKLOAD_POD_NAME_PATTERN.search(pod_name)
  if match:
    return int(match.group(1)), int(match.group(2))
  return (0, 0)


def _find_target_pod_node(
    project_id: str,
    region: str,
    cluster_name: str,
    workload_id: str,
    last_node: bool = False,
    namespace: str = "default",
    cluster_location: Optional[str] = None,
) -> str:
  """find the node name for the workload.

  Args:
    cluster_location: The location the caller addressed the cluster by. Used
      as the node's zone only if the node carries no zone label and the
      location is itself a zone (zonal cluster); a region is never used.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  pods = list_workload_pods(
      core_api,
      workload_id,
      use_pathways=False,
      workload_kind=WorkloadKind.JOBSET,
      namespace=namespace,
  )

  pod_node_pairs = [
      (pod.metadata.name, pod.spec.node_name)
      for pod in pods.items
      if pod.status.phase == "Running"
      and _WORKLOAD_POD_NAME_PATTERN.search(pod.metadata.name)
  ]
  if not pod_node_pairs:
    raise AirflowFailException(
        f"No running pods found for workload {workload_id} matching pattern"
        f" {_WORKLOAD_POD_NAME_PATTERN.pattern}."
    )

  # Find the pod with the highest slice and pod numbers.
  # Sort by slice number, then by pod number, and get the last (highest) one
  sorted_pairs = sorted(pod_node_pairs, key=lambda x: extract_numbers(x[0]))
  target_pod, target_node = sorted_pairs[0]
  if last_node:
    target_pod, target_node = sorted_pairs[-1]

  # The node's own topology label is the authoritative source for its zone.
  # The cluster location is only a substitute when it is itself a zone: for a
  # regional cluster it is a region (gcluster clusters carry a region in their
  # zone field), which Compute Engine rejects, so in that case fail rather
  # than guess.
  node = core_api.read_node(name=target_node)
  labels = (node.metadata.labels or {}) if node.metadata else {}
  target_zone = labels.get("topology.kubernetes.io/zone") or labels.get(
      "failure-domain.beta.kubernetes.io/zone"
  )
  if not target_zone and cluster_location and is_zone(cluster_location):
    logging.warning(
        "Node %s (pod %s) has no zone label; using the zonal cluster"
        " location %s.",
        target_node,
        target_pod,
        cluster_location,
    )
    target_zone = cluster_location
  if not target_zone:
    raise AirflowFailException(
        f"Node {target_node} (pod {target_pod}) has no zone label and the"
        f" cluster location {cluster_location!r} is not a zone; refusing to"
        " delete without a verified zone."
    )

  logging.info("Identified Pod for node deletion:")
  logging.info(f"  Pod Name:   {target_pod}")
  logging.info(f"  Node Name:  {target_node}")
  logging.info(f"  Node Zone:  {target_zone}")
  logging.info("-" * 72)

  delete_info = {
      "pod": target_pod,
      "node": target_node,
      "zone": target_zone,
  }
  return delete_info


# Upper bound on how long `delete_node` waits for Compute Engine to finish
# deleting the instance. Node deletion normally completes within minutes.
NODE_DELETE_TIMEOUT_SECONDS = 600


@task
def delete_node(
    cluster_name: str,
    workload_id: str,
    zone: str,
    project: str,
    dry_run: bool = False,
    last_node: bool = False,
    namespace: str = "default",
) -> None:
  """Deletes one of the workload's nodes and waits for the deletion to finish.

  `zone` is the location the cluster is addressed by. It is a region for
  gcluster clusters, so the instance zone comes from the node's own label and
  `zone` is only used as a fallback when it is itself a zone.
  """
  delete_info = _find_target_pod_node(
      project,
      zone_to_region(zone),
      cluster_name,
      workload_id,
      last_node,
      namespace=namespace,
      cluster_location=zone,
  )
  node_name = delete_info["node"]
  node_zone = delete_info["zone"]
  # Delete the specified compute instance.
  if dry_run:
    logging.info(
        f"DRY RUN: Would delete node: {node_name}"
        f"in zone: {node_zone} (project: {project})"
    )
    return

  logging.info(f"Proceeding to delete node: {node_name}")
  try:
    # Initialize the Compute Engine client
    instances_client = compute_v1.InstancesClient()

    # Delete the instance
    operation = instances_client.delete(
        project=project, zone=node_zone, instance=node_name
    )
    logging.info(f"Deletion operation started for node: {node_name}")
    logging.info(f"Operation: {operation.name}")

    # `delete` only submits a long-running operation. Wait for it so the
    # interruption flow does not continue with the node still alive, and
    # surface a failed deletion instead of reporting success.
    operation.result(timeout=NODE_DELETE_TIMEOUT_SECONDS)
    if operation.error_code:
      raise AirflowFailException(
          f"Deleting node {node_name} failed: [{operation.error_code}]"
          f" {operation.error_message}"
      )
    for warning in getattr(operation, "warnings", None) or []:
      logging.warning(
          f"Deleting node {node_name}: {warning.code}: {warning.message}"
      )
    logging.info(f"Deleted node: {node_name}")
  except Exception:
    logging.error(f"Error deleting node {node_name}")
    raise
