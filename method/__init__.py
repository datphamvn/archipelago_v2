from method.eoh import EoH
from method.funsearch import FunSearch
from method.mcts_ahd import MCTSAHD

METHODS = {"eoh": EoH, "funsearch": FunSearch, "mcts_ahd": MCTSAHD}

__all__ = ["EoH", "FunSearch", "MCTSAHD", "METHODS"]
