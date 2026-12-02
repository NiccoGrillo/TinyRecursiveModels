"""Observe statement boundary states without changing the pinned Karel execution."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from experiments.adaptive_karel.audit import grid_key, wrap
from experiments.adaptive_karel.proposals import mismatch


@dataclass
class Point:
    entry: object
    delta: np.ndarray


@dataclass
class Run:
    key: tuple
    vector: np.ndarray
    ticks: int
    ns: int
    points: dict


def features(world):
    angle = ("north","east","south","west").index(world.heroDir)
    heading = [float(i==angle) for i in range(4)]
    markers = world.markers
    return np.asarray([world.heroRow,world.heroCol,*heading,markers.sum(),
                       np.count_nonzero(markers),markers[world.heroRow,world.heroCol]],dtype=float)


def context(world):
    return world.heroDir, bool(world.markers[world.heroRow,world.heroCol])


class OffsetLocation:
    def __init__(self, location, offset):
        self.location = location
        self.offset = offset

    def add(self, relationship, index):
        return self.location.add(relationship,index+self.offset)


def trace_emulator(module):
    base = module.FastEmulator

    class Traced(base):
        def _FastEmulator__emulate_block(self, parent, relationship, location, state):
            for index,node in enumerate(parent[relationship]):
                path = tuple(part for step in location.tuples for part in (step.name,step.index))
                path += (relationship,index)
                if path in self.points:
                    # A repeatedly visited point is outside the simple delta proxy.
                    self.points[path] = None
                    super()._FastEmulator__emulate_block(
                        {relationship:[node]},relationship,OffsetLocation(location,index),state)
                else:
                    self.points[path] = None
                    entry = deepcopy(state.world)
                    super()._FastEmulator__emulate_block(
                        {relationship:[node]},relationship,OffsetLocation(location,index),state)
                    self.points[path] = Point(entry,features(state.world)-features(entry))

        def emulate(self, ast, inpgrid):
            self.points = {}
            return super().emulate(ast,inpgrid)

    return Traced(max_ticks=400,max_actions=200)


def run(emulator, program, world, trace=False):
    start = perf_counter_ns()
    out = emulator.emulate(wrap(program),world)
    elapsed = perf_counter_ns()-start
    key = grid_key(out.outgrid) if out.status=="OK" else (out.status,)
    return Run(key,features(out.outgrid),len(out.ticks)+1,elapsed,emulator.points if trace else {})


def visible_quality(code, size, results, goals):
    correct = tuple(result.key==goal for result,goal in zip(results,goals,strict=True))
    distance = sum(mismatch(result.key,goal) for result,goal in zip(results,goals,strict=True))
    return correct,(-sum(correct),int(distance),size,code)
