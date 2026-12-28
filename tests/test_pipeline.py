from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

INDEX = ROOT / 'data' / 'processed' / 'main_index.csv'


@pytest.fixture
def dataset():

    if not INDEX.is_file():
        pytest.skip('Run data preparation first.')

    return pd.read_csv(INDEX)


def test_dataset_size(dataset):

    assert len(dataset) == 54
    assert dataset['food_count'].sum() == 78


def test_photo_ids(dataset):

    assert dataset['photo_id'].is_unique
    assert dataset['source_id'].is_unique


def test_session_distribution(dataset):

    expected = {
        'A': 4,
        'B': 18,
        'C': 18,
        'D': 8,
        'E': 6
    }

    actual = dataset['session'].value_counts().to_dict()

    assert actual == expected


def test_image_paths(dataset):

    for filepath in dataset['filepath']:

        assert (ROOT / filepath).is_file()