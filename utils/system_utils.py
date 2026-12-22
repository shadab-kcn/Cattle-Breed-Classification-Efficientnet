import random
import time
import logging

import numpy as np
import torch


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Timer:

    def __enter__(self):

        self.start = time.perf_counter()

        return self

    def __exit__(self, *args):

        self.elapsed = time.perf_counter() - self.start