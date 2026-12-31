"""v2의 runner. goalkeeper checkpoint를 이어받아 시작할 수 있다."""

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner import GoalkeeperRunner


class GoalkeeperV2Runner(GoalkeeperRunner):
    """``init_goalkeeper``가 있으면 그 checkpoint에서, 없으면 v1처럼 29999에서 시작하는 runner."""

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """불러온 정책이 없고 ``init_goalkeeper``가 있으면 먼저 이어받은 뒤 학습한다."""
        checkpoint = self.cfg.get("init_goalkeeper")
        if checkpoint and not self._has_policy:
            self.load(checkpoint, map_location=self.device)
            print(f"[INFO]: Continuing from goalkeeper checkpoint: {checkpoint}")
        super().learn(num_learning_iterations, init_at_random_ep_len)
