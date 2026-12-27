from __future__ import annotations

import json
from pathlib import Path

import pytest

from cellulose_forge import cli
from cellulose_forge.limitations import (
    LIMITATIONS,
    agent_instructions,
    limitation_codes,
    limitations_for,
    render_markdown,
)
from cellulose_forge.polymer_profiles import (
    POLYMER_PROFILES,
    capability_error,
    engine_capability_error,
)
from cellulose_forge.refusals import REFUSALS, coded_refusal, parse_coded_refusal

DOCUMENT = Path(__file__).parents[2] / "docs" / "limitations.md"
FORCE_FIELDS = {name for profile in POLYMER_PROFILES.values() for name in profile.force_fields}


def test_codes_are_unique_and_scopes_name_real_choices() -> None:
    codes = [limit.code for limit in LIMITATIONS]
    assert len(codes) == len(set(codes))
    for limit in LIMITATIONS:
        assert limit.summary.endswith(".")
        assert limit.force_fields <= FORCE_FIELDS
        assert limit.polymers <= set(POLYMER_PROFILES)
        assert not (
            limit.general
            and (limit.force_fields or limit.polymers or limit.shapes or limit.engines)
        )


def test_refusal_codes_are_unique_and_round_trip() -> None:
    codes = [refusal.code for refusal in REFUSALS]
    assert len(codes) == len(set(codes))
    for refusal in REFUSALS:
        message = coded_refusal(refusal.code, "human explanation")
        assert parse_coded_refusal(message) == (refusal.code, "human explanation")
    assert parse_coded_refusal("ordinary refusal") == (None, "ordinary refusal")


def test_generated_document_matches_the_registry() -> None:
    assert DOCUMENT.read_text(encoding="utf-8") == render_markdown()


def test_limits_are_filtered_by_force_field_and_polymer() -> None:
    amoeba = {limit.code for limit in limitations_for(force_field="amoeba")}
    assert "amoeba_scope" in amoeba
    assert amoeba.isdisjoint({"drude_scope", "chitin_scope", "mannan_coordinate_only"})
    assert limitation_codes(force_field="none", polymer="mannan") == ["mannan_coordinate_only"]
    assert limitation_codes(force_field="charmm-drude", polymer="cellulose") == [
        "polarizable_stability_scope",
        "drude_scope",
    ]
    assert "namd_charmm_only" in limitation_codes(
        force_field="charmm-drude", polymer="cellulose", engines=["namd"]
    )
    assert "lattice_benchmark_scope" not in limitation_codes(force_field="glycam", polymer="chitin")
    assert "unit_cell_coordinate_only" not in limitation_codes(
        force_field="none", polymer="cellulose", shape="slab"
    )
    assert "unit_cell_coordinate_only" in limitation_codes(
        force_field="none", polymer="cellulose", shape="unit-cell"
    )


def test_agent_instructions_carry_every_general_limit() -> None:
    text = agent_instructions()
    for limit in LIMITATIONS:
        assert (limit.summary in text) == limit.general
    assert "limits=true" in text
    assert "Pre-flight, before every build" in text
    assert "After every build" in text


@pytest.mark.parametrize(
    ("polymer", "force_field", "shape", "engines", "boundary"),
    [
        # mannan_coordinate_only
        ("mannan", "glycam", "bulk", ("gromacs",), "periodic"),
        # chitin_scope
        ("chitin", "charmm36", "fibril", ("gromacs",), "finite"),
        ("chitin", "opls-aa", "slab", ("gromacs",), "finite"),
        ("chitin", "charmm-drude", "slab", ("openmm",), "finite"),
        ("chitin", "amoeba", "slab", ("openmm",), "finite"),
        # namd_charmm_only
        ("cellulose", "glycam", "slab", ("namd",), "finite"),
        # drude_scope and amoeba_scope
        ("cellulose", "charmm-drude", "slab", ("gromacs",), "finite"),
        ("cellulose", "amoeba", "slab", ("namd",), "finite"),
        ("cellulose", "amoeba", "bulk", ("openmm",), "periodic"),
    ],
)
def test_declared_scope_limits_are_enforced_by_the_core(
    polymer: str, force_field: str, shape: str, engines: tuple[str, ...], boundary: str
) -> None:
    refusal = capability_error(
        polymer, force_field, shape, engines, boundary
    ) or engine_capability_error(polymer, force_field, engines)
    assert refusal is not None


def test_cli_lists_limits_as_text_json_and_markdown(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["limitations", "--force-field", "amoeba"]) == 0
    text = capsys.readouterr().out
    assert "amoeba_scope:" in text
    assert "drude_scope" not in text

    assert cli.main(["limitations", "--polymer", "mannan", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {"code", "summary"} == set(listed[0])
    assert "mannan_coordinate_only" in {entry["code"] for entry in listed}

    assert cli.main(["limitations", "--markdown"]) == 0
    assert capsys.readouterr().out == render_markdown()


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (
            [
                "--polymer",
                "cellulose",
                "--shape",
                "slab",
                "--face",
                "1",
                "1",
                "0",
                "--chain-boundary",
                "finite",
                "--force-field",
                "amoeba",
                "--md-engine",
                "gromacs",
            ],
            "CF_ENGINE_FORCE_FIELD_MISMATCH",
        ),
        (
            [
                "--polymer",
                "cellulose",
                "--shape",
                "bulk",
                "--cells",
                "2",
                "2",
                "2",
                "--chain-boundary",
                "periodic",
                "--force-field",
                "amoeba",
                "--amoeba-source-directory",
                ".",
            ],
            "CF_POLARIZABLE_SCOPE",
        ),
        (
            [
                "--polymer",
                "cellulose",
                "--shape",
                "slab",
                "--face",
                "1",
                "1",
                "0",
                "--chain-boundary",
                "periodic",
                "--force-field",
                "charmm-drude",
                "--drude-toppar-directory",
                ".",
            ],
            "CF_CHAIN_BOUNDARY_SCOPE",
        ),
    ],
)
def test_selected_cli_scope_refusals_have_stable_codes(
    arguments: list[str], code: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main(
            [
                "build",
                "--allomorph",
                "I-beta",
                *arguments,
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert f"[{code}]" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
