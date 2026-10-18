"""Locate the competition inputs and saved prediction tables."""

from dataclasses import dataclass
from pathlib import Path
import json

RAW_FILENAMES = ('Cities.csv', 'Conferences.csv', 'MConferenceTourneyGames.csv', 'MGameCities.csv', 'MMasseyOrdinals.csv', 'MNCAATourneyCompactResults.csv', 'MNCAATourneyDetailedResults.csv', 'MNCAATourneySeedRoundSlots.csv', 'MNCAATourneySeeds.csv', 'MNCAATourneySlots.csv', 'MRegularSeasonCompactResults.csv', 'MRegularSeasonDetailedResults.csv', 'MSeasons.csv', 'MSecondaryTourneyCompactResults.csv', 'MSecondaryTourneyTeams.csv', 'MTeamCoaches.csv', 'MTeamConferences.csv', 'MTeamSpellings.csv', 'MTeams.csv', 'SampleSubmissionStage1.csv', 'SampleSubmissionStage2.csv', 'WConferenceTourneyGames.csv', 'WGameCities.csv', 'WNCAATourneyCompactResults.csv', 'WNCAATourneyDetailedResults.csv', 'WNCAATourneySeeds.csv', 'WNCAATourneySlots.csv', 'WRegularSeasonCompactResults.csv', 'WRegularSeasonDetailedResults.csv', 'WSeasons.csv', 'WSecondaryTourneyCompactResults.csv', 'WSecondaryTourneyTeams.csv', 'WTeamConferences.csv', 'WTeamSpellings.csv', 'WTeams.csv')

@dataclass(frozen=True)
class ProjectPaths:
    """Locate the raw data and saved probabilities used for tournament prediction."""
    root: Path

    @classmethod
    def discover(cls, root: Path | None = None):
        """Locate the project containing the competition data and prediction settings."""
        root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
        if not (root / "config.json").is_file() or not (root / "data/raw").is_dir():
            raise FileNotFoundError(f"Not a complete SC4000 repository: {root}")
        return cls(root)

    @property
    def raw(self): return self.root / "data/raw"

    @property
    def reference(self): return self.root / "data/reference"

    def configuration(self) -> dict:
        """Load the prediction season, execution mode, and training settings."""
        return json.loads((self.root / "config.json").read_text())
