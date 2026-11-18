"""Episode assembly quality on a synthetic chat, measured against its ground truth."""

from dataclasses import dataclass

from sarafan.models import Episode
from sarafan.synth.generator import GroundTruth


@dataclass(frozen=True)
class EpisodeQuality:
    qa_facts: int
    qa_together: int  # question and answer in the same episode
    episodes: int
    mixed: int  # episodes holding messages of more than one conversation

    @property
    def together_share(self) -> float:
        return self.qa_together / self.qa_facts if self.qa_facts else 1.0

    @property
    def mixed_share(self) -> float:
        return self.mixed / self.episodes if self.episodes else 0.0


def episode_quality(truth: GroundTruth, episodes: list[Episode]) -> EpisodeQuality:
    episode_of = {m: e.episode_id for e in episodes for m in e.message_ids}
    thread_of = {m.message_id: m.thread_id for m in truth.messages}
    qa = [f for f in truth.facts if f.question_message_id is not None]
    together = sum(
        1
        for f in qa
        if f.question_message_id in episode_of
        and episode_of[f.question_message_id] == episode_of.get(f.answer_message_id)
    )
    mixed = sum(1 for e in episodes if len({thread_of[m] for m in e.message_ids}) > 1)
    return EpisodeQuality(
        qa_facts=len(qa), qa_together=together, episodes=len(episodes), mixed=mixed
    )
