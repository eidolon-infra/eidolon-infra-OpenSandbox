# Copyright 2026 The OpenSandbox Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Creates with an ID that the caller chose: at most one sandbox per ID, and never the loss of it."""

import asyncio
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from kubernetes.client import ApiException

from opensandbox_server.api.schema import PVC, CreateSandboxRequest, ImageSpec, ResourceLimits, Volume
from opensandbox_server.services.k8s.pvc_inventory import ManagedPvc


class Cluster:
    """The workloads and claims there are. Kubernetes refuses a second object with the same name."""

    def __init__(self, service, provider):
        self.workloads: dict[str, str] = {}  # name to uid
        self.claims: set[str] = set()
        self.hidden = False  # what was created is not in the server's cache yet
        self.created = 0
        provider.get_workload.side_effect = self.get
        provider.create_workload.side_effect = self.create
        provider.delete_workload.side_effect = self.delete
        self.patches = [
            patch.object(service, "_ensure_pvc_volumes", side_effect=self.ensure_claims),
            patch.object(service, "_attach_pvc_owner_references"),
            patch.object(service, "_cleanup_managed_pvcs", side_effect=lambda *_: self.claims.clear()),
        ]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *_):
        for p in self.patches:
            p.stop()

    def get(self, sandbox_id, namespace):
        uid = self.workloads.get(sandbox_id)
        return {"metadata": {"name": sandbox_id, "uid": uid}} if uid and not self.hidden else None

    def create(self, sandbox_id, **_):
        if sandbox_id in self.workloads:
            raise ApiException(status=409, reason="AlreadyExists")
        self.created += 1
        self.workloads[sandbox_id] = f"uid-{self.created}"
        return {"name": sandbox_id, "uid": self.workloads[sandbox_id]}

    def delete(self, sandbox_id, namespace):
        if self.workloads.pop(sandbox_id, None) is None:
            raise ApiException(status=404)

    def ensure_claims(self, volumes, sandbox_id):
        new = {v.pvc.claim_name for v in volumes} - self.claims
        self.claims |= new
        return [ManagedPvc(name, "uid") for name in new]


@pytest.fixture
def cluster(k8s_service):
    with Cluster(k8s_service, k8s_service.workload_provider) as c:
        yield c


def _request(sandbox_id=None):
    return CreateSandboxRequest(
        sandboxId=sandbox_id,
        image=ImageSpec(uri="python:3.11"),
        entrypoint=["sleep", "3600"],
        timeout=3600,
        resourceLimits=ResourceLimits(root={"cpu": "1", "memory": "1Gi"}),
        volumes=[Volume(
            name="data",
            mountPath="/data",
            pvc=PVC(claimName="auto-data", createIfNotExists=True, deleteOnSandboxTermination=True),
        )],
    )


def _ready(service, result=None):
    async def wait(**_):
        if isinstance(result, BaseException):
            raise result
        return {"metadata": {}}

    service.workload_provider.get_status.return_value = {
        "state": "Running", "reason": "", "message": "", "last_transition_at": None,
    }
    return patch.object(service, "_wait_for_sandbox_ready", side_effect=wait)


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_second_create_leaves_the_first_sandbox_and_its_volumes(k8s_service, cluster, hidden):
    sandbox_id = str(uuid4())
    with _ready(k8s_service):
        first = await k8s_service.create_sandbox(_request(sandbox_id))
        assert first.id == sandbox_id
        before = dict(cluster.workloads)
        cluster.hidden = hidden  # then only Kubernetes notices
        with pytest.raises(HTTPException) as refused:
            await k8s_service.create_sandbox(_request(sandbox_id))
    assert refused.value.status_code == 409
    assert refused.value.detail["code"] == "SANDBOX::ID_EXISTS"
    assert cluster.workloads == before
    assert cluster.claims == {"auto-data"}


@pytest.mark.asyncio
async def test_id_can_be_used_again_after_its_sandbox_is_gone(k8s_service, cluster):
    sandbox_id = str(uuid4())
    with _ready(k8s_service):
        await k8s_service.create_sandbox(_request(sandbox_id))
        cluster.delete(sandbox_id, "")
        assert (await k8s_service.create_sandbox(_request(sandbox_id))).id == sandbox_id
    assert cluster.created == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("chosen", [True, False])
async def test_cancelled_create_keeps_a_sandbox_whose_id_is_known(k8s_service, cluster, chosen):
    waiting = asyncio.Event()

    async def wait(**_):
        waiting.set()
        await asyncio.Future()

    with patch.object(k8s_service, "_wait_for_sandbox_ready", side_effect=wait):
        creation = asyncio.create_task(k8s_service.create_sandbox(_request(str(uuid4()) if chosen else None)))
        await asyncio.wait_for(waiting.wait(), timeout=5)
        creation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(creation, timeout=5)
    assert len(cluster.workloads) == len(cluster.claims) == (1 if chosen else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("replaced", [False, True])
async def test_failed_start_deletes_only_what_the_request_created(k8s_service, cluster, replaced):
    sandbox_id = str(uuid4())

    async def wait(**_):
        if replaced:  # deleted, and created again by the next request, before this one noticed
            cluster.workloads[sandbox_id] = "uid-of-the-next"
        raise HTTPException(status_code=504, detail={"code": "TIMEOUT", "message": "not ready"})

    with patch.object(k8s_service, "_wait_for_sandbox_ready", side_effect=wait):
        with pytest.raises(HTTPException) as failed:
            await k8s_service.create_sandbox(_request(sandbox_id))
    assert failed.value.status_code == 504
    assert cluster.workloads == ({sandbox_id: "uid-of-the-next"} if replaced else {})
