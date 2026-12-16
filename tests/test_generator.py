import pytest
import pandas as pd
import yaml
import numpy as np
from src.constants import RAW_DATA_PATH, GENERATOR_CONFIG_PATH, HIDDEN_DATA_PATH, RANDOM_STATE
from src.generator import generate_dataset

with open(GENERATOR_CONFIG_PATH, mode='r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

@pytest.fixture(scope='session')
def data():
    return pd.read_csv(RAW_DATA_PATH)

@pytest.fixture(scope='session')
def hidden_data():
    return pd.read_csv(HIDDEN_DATA_PATH)

def test_columns(data):
    expected = {
        'passenger_id',
        'age',
        'deck',
        'distance_m',
        'luggage_count',
        'briefing',
        'arrived_in_time'
    }
    assert set(data.columns) == expected
    assert data.columns.is_unique

def test_table_empty(data):
    assert not data.empty

@pytest.mark.parametrize(
    "column, low, high",
    [
        ("age", cfg['distributions']['age']['low'], cfg['distributions']['age']['high']),

    ]
)
def test_age(data, column, low, high):
    assert data[column].dropna().between(low, high).all()

@pytest.mark.parametrize("deck", ["lower", "middle", "upper"])
def test_distance_values(data, deck):
    bounds = cfg['distributions']['distance_m'][deck]

    distance = data.loc[data['deck'] == deck, 'distance_m']

    assert distance.between(bounds['low'], bounds['high']).all()

def test_passenger_id_unique(data):
    assert data['passenger_id'].is_unique

def test_passenger_id_nan(data):
    assert not data['passenger_id'].hasnans


def test_len_table(data):
    assert cfg["dataset"]['n_samples'] == len(data['passenger_id'])

def test_values_briefing(data):
    assert data['briefing'].isin(cfg['distributions']['briefing']['values']).all()

def test_values_luggage_count(data):
    assert data['luggage_count'].isin(cfg['distributions']['luggage_count']['values']).all()

def test_values_deck(data):
    assert data['deck'].isin(cfg['distributions']['deck']['values']).all()

def test_values_arrived_in_time(data):
    assert data['arrived_in_time'].isin([0, 1]).all()

def test_age_nan(data):
    mask = data['age'].isna()
    assert mask.any()


def test_missing_values(data):
    assert not data.drop(columns='age').isna().any().any()

def test_order_id(data, hidden_data):
    assert data['passenger_id'].equals(hidden_data['passenger_id'])

def test_speed_positive(hidden_data):
    mask = hidden_data['actual_speed'] > 0
    assert mask.all()

def test_is_arrived(hidden_data, data):
    arrived = data['arrived_in_time']
    total_time = hidden_data['total_time']
    mask = total_time <= cfg['hidden_model']['time_limit_sec']
    assert (arrived + mask).isin([0, 2]).all()

def test_hidden_columns(hidden_data):
    expected = {
      'passenger_id',
       "actual_speed",
        'start_delay',
        "travel_time",
        'random_delay',
        'total_time'
    }
    assert set(hidden_data.columns) == expected
    assert hidden_data.columns.is_unique

def test_seed(data, hidden_data):
    new_data_same_seed, new_hidden_data_same_seed = generate_dataset(np.random.default_rng(RANDOM_STATE))
    pd.testing.assert_frame_equal(new_data_same_seed, data, check_dtype=False)
    pd.testing.assert_frame_equal(new_hidden_data_same_seed, hidden_data, check_dtype=False)

