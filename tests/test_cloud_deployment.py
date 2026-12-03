"""Check cost and access safeguards in the local cloud template."""

import json
from pathlib import Path

import yaml


def test_cloud_template_starts_stopped_and_scopes_artifacts():
    root = Path(__file__).resolve().parents[1]
    template = json.loads((root / "infra/ecs-replay.json").read_text())
    resources = template["Resources"]
    assert resources["Service"]["Properties"]["DesiredCount"] == 0
    assert resources["Task"]["Properties"]["Memory"] == "2048"
    ingress = resources["ApiSecurityGroup"]["Properties"]["SecurityGroupIngress"]
    assert len(ingress) == 1 and ingress[0]["CidrIp"] == {"Ref": "AllowedClientCidr"}
    assert template["Parameters"]["AllowedClientCidr"]["AllowedPattern"].endswith("/32$")
    statement = resources["TaskRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"][0]
    assert statement["Action"] == ["s3:GetObject"]
    manifest = yaml.safe_load((root / "configs/cloud_runtime.yaml").read_text())
    arns = [item["Fn::Sub"] for item in statement["Resource"]]
    assert len(arns) == len(manifest["artifacts"])
    for item in manifest["artifacts"]:
        assert any(arn.endswith("/${ArtifactPrefix}/" + item["key"]) for arn in arns)
