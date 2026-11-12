from method.archipelago import Archipelago
from method.eoh import EoH
from method.funsearch import FunSearch
from method.mcts_ahd import MCTSAHD

METHODS = {"eoh": EoH, "funsearch": FunSearch, "mcts_ahd": MCTSAHD, "archipelago": Archipelago}

__all__ = ["Archipelago", "EoH", "FunSearch", "MCTSAHD", "METHODS"]
