# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A DAG to run MXLA MaxText tests.
"""
import datetime
from airflow import models
from airflow.models.baseoperator import chain
from airflow.utils.task_group import TaskGroup
from dags import composer_env
from dags.common import test_owner
from dags.common.vm_resource import DockerImage, GkeClusters
from dags.multipod.configs import gke_config

# Run once a day at 5 pm UTC (1 am PST)
SCHEDULED_TIME = "0 17 * * *" if composer_env.is_prod_env() else None
# gcluster requests a `v6e-8` slice as one ct6e-standard-8t host, but
# TPU_V6E_8_CLUSTER builds each v6e-8 slice from two ct6e-standard-4t hosts in
# 2x4, the shape XPK uses for v6e-8 (so the XPK runs did not need this). This
# topology makes gcluster request ct6e-standard-4t hosts in 2x4 instead. It is
# not added to `_V6E_MULTI_HOST_TOPOLOGIES` in `xlml/utils/gcluster.py`: that
# would also turn the single-host v6e-8 runs on other clusters, such as
# bodaborg-v6e-nap, into multi-host ones.
V6E_8_TOPOLOGY = "2x4"

with models.DAG(
    dag_id="mxla_maxtext_nightly_gke",
    schedule=SCHEDULED_TIME,
    tags=[
        "multipod_team",
        "maxtext",
        "gke",
        "nightly",
        "mlscale_perfx",
        "TPU",
        "v5p-8",
        "v6e-8",
    ],
    start_date=datetime.datetime(2024, 3, 12),
    catchup=False,
) as dag:
  jax_nightly_image = DockerImage.MAXTEXT_TPU_JAX_NIGHTLY
  default_test_name = "mxla-maxtext-nightly-gke"

  quarantine_task_group = TaskGroup(
      group_id="Quarantine", dag=dag, prefix_group_id=False
  )

  # v5p tests
  maxtext_nightly_1slice_v5p_8 = gke_config.get_gke_maxtext_nightly_config(
      cluster=GkeClusters.TPU_V5P_8_CLUSTER_V2_REGIONAL,
      use_gcluster=True,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.AIRFLOW,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_2slice_v5p_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=2,
      cluster=GkeClusters.TPU_V5P_8_CLUSTER_V2_REGIONAL,
      use_gcluster=True,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.AIRFLOW,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_4slice_v5p_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=4,
      cluster=GkeClusters.TPU_V5P_8_CLUSTER_V2_REGIONAL,
      use_gcluster=True,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.AIRFLOW,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_8slice_v5p_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=8,
      cluster=GkeClusters.TPU_V5P_8_CLUSTER_V2_REGIONAL,
      use_gcluster=True,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.AIRFLOW,
  ).run_with_quarantine(quarantine_task_group)

  # v6e tests
  maxtext_nightly_1slice_v6e_8 = gke_config.get_gke_maxtext_nightly_config(
      cluster=GkeClusters.TPU_V6E_8_CLUSTER,
      use_gcluster=True,
      topology=V6E_8_TOPOLOGY,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.RISHABH_B,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_2slice_v6e_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=2,
      cluster=GkeClusters.TPU_V6E_8_CLUSTER,
      use_gcluster=True,
      topology=V6E_8_TOPOLOGY,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.RISHABH_B,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_4slice_v6e_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=4,
      cluster=GkeClusters.TPU_V6E_8_CLUSTER,
      use_gcluster=True,
      topology=V6E_8_TOPOLOGY,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.RISHABH_B,
  ).run_with_quarantine(quarantine_task_group)

  maxtext_nightly_8slice_v6e_8 = gke_config.get_gke_maxtext_nightly_config(
      num_slices=8,
      cluster=GkeClusters.TPU_V6E_8_CLUSTER,
      use_gcluster=True,
      topology=V6E_8_TOPOLOGY,
      time_out_in_min=60,
      test_name=default_test_name,
      docker_image=jax_nightly_image.value,
      test_owner=test_owner.RISHABH_B,
  ).run_with_quarantine(quarantine_task_group)

  # Define dependencies for v5p tests to run sequentially
  chain(
      maxtext_nightly_1slice_v5p_8,
      maxtext_nightly_2slice_v5p_8,
      maxtext_nightly_4slice_v5p_8,
      maxtext_nightly_8slice_v5p_8,
  )

  # Define dependencies for v6e tests to run sequentially
  chain(
      maxtext_nightly_1slice_v6e_8,
      maxtext_nightly_2slice_v6e_8,
      maxtext_nightly_4slice_v6e_8,
      maxtext_nightly_8slice_v6e_8,
  )
