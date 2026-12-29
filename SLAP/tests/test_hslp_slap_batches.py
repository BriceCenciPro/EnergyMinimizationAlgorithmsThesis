import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from pySlap.F.objects import Position, Tote


def module_stub(name, **symbols):
    module = ModuleType(name)
    for symbol, value in symbols.items():
        setattr(module, symbol, value)
    return module


dependency_stubs = {
    "pySlap.F.simulation": module_stub("pySlap.F.simulation", Simul=object),
    "pySlap.SQ.SP1": module_stub("pySlap.SQ.SP1", SP1=object),
    "pySlap.SQ.SP2": module_stub("pySlap.SQ.SP2", SP2=object),
    "pySlap.SQ.SP3": module_stub("pySlap.SQ.SP3", SP3=object),
    "pySlap.SL.SLP": module_stub("pySlap.SL.SLP", SLP1_2=object),
}
heuristics_spec = importlib.util.spec_from_file_location(
    "hslp_module_under_test",
    Path(__file__).resolve().parents[1]
    / "pySlap"
    / "SL"
    / "heuristics.py",
)
assert heuristics_spec is not None
assert heuristics_spec.loader is not None
heuristics = importlib.util.module_from_spec(heuristics_spec)
with patch.dict(sys.modules, dependency_stubs):
    heuristics_spec.loader.exec_module(heuristics)


class FakeWarehouseState:
    def __init__(self, totes):
        self.occupied = {
            (tote.current_loc.aisle, tote.current_loc.rack, tote.current_loc.loc):
                tote.product
            for tote in totes
        }

    def liberer(self, aisle, rack, loc):
        self.occupied.pop((aisle, rack, loc), None)

    def occuper(self, aisle, rack, loc, product):
        self.occupied[(aisle, rack, loc)] = product


class HSLPSlapBatchTests(unittest.TestCase):
    def test_solves_one_pending_block_per_k_waves_and_applies_one_group_at_a_time(self):
        totes = []
        for index in range(5):
            position = Position(
                1,
                "left",
                index % 2 + 1,
                20 + index,
            )
            totes.append(Tote(
                id=f"initial-{index}",
                product=f"p{index}",
                weight=1.0,
                initial_location=position,
                destination_location=position,
            ))
        instance = SimpleNamespace(
            k_waves=2,
            totes_waves=[[tote] for tote in totes],
            distances=None,
            etat=FakeWarehouseState(totes),
        )
        slap_batches = []
        sp1_batches = []
        sp1_observations = []

        class FakeSLP:
            def __init__(self, instance, storages, retrievals, heuristic):
                self.storages = storages
                slap_batches.append([tote.product for tote in storages])

            def solve(self, **kwargs):
                plan_number = len(slap_batches)
                return {
                    "Best positions": {
                        tote: (
                            1,
                            "left",
                            index % 2 + 1,
                            100 + 10 * plan_number + index,
                        )
                        for index, tote in enumerate(self.storages)
                    }
                }

        class FakeSP1:
            def __init__(self, instance, S_totes):
                self.storages = S_totes

            def solve(self, method):
                sp1_batches.append(
                    [tote.product for tote in self.storages]
                )
                sp1_observations.append(
                    {
                        tote.product: tote.destination_loc.loc
                        for tote in totes
                    }
                )
                return object()

        class FakeSP2:
            def __init__(self, *args, **kwargs):
                pass

            def solve(self, **kwargs):
                return object()

        class FakeSP3:
            def __init__(self, *args, **kwargs):
                pass

            def solve(self, **kwargs):
                return object()

        class FakeSimulation:
            def __init__(self, *args, **kwargs):
                pass

            def process(self):
                return 0.0, 0.0

        with (
            patch.object(heuristics, "SLP1_2", FakeSLP),
            patch.object(heuristics, "SP1", FakeSP1),
            patch.object(heuristics, "SP2", FakeSP2),
            patch.object(heuristics, "SP3", FakeSP3),
            patch.object(
                heuristics,
                "Simul",
                side_effect=lambda *args, **kwargs: FakeSimulation(),
            ),
            patch.object(heuristics, "_tote_dispersion", return_value=0.0),
            patch.object(heuristics, "_class_dispersion", return_value={}),
        ):
            heuristics.HSLP(instance, randomstate=1)

        self.assertEqual(
            slap_batches,
            [["p0", "p1"], ["p2", "p3"], ["p4"]],
        )
        self.assertEqual(
            sp1_batches,
            [["p0"], ["p1"], ["p2"], ["p3"], ["p4"]],
        )
        self.assertEqual(sp1_observations[0]["p1"], 2)


if __name__ == "__main__":
    unittest.main()
