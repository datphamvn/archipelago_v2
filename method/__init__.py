from method.archipelago import Archipelago
from method.eoh import EoH
from method.funsearch import FunSearch
from method.hsevo import HSEvo
from method.mcts_ahd import MCTSAHD
from method.partevo import PartEvo
from method.reevo import ReEvo

METHODS = {"eoh": EoH, "funsearch": FunSearch, "mcts_ahd": MCTSAHD, "reevo": ReEvo, "hsevo": HSEvo,
           "partevo": PartEvo, "archipelago": Archipelago}

__all__ = ["Archipelago", "EoH", "FunSearch", "HSEvo", "MCTSAHD", "PartEvo", "ReEvo", "METHODS"]
