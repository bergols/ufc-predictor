"""
O fechamento grava a identidade das lutas (`identidade.gravar_identidade`).

Em 24/nov o 21/11 foi fechado com vencedor e sem `event_uid`/`fight_uid`: o
ciclo nunca chamava o preenchimento, que em 14/11 tinha sido um passo a mao.
A suite pegou so em 01/dez (test_linha_sem_event_uid_fica_pendente_e_nao_
presumida), quando o ciclo ja tinha registrado o card seguinte.
"""
import numpy as np
import pandas as pd
import pytest

import config
from src import identidade
from src.prediction_history import HISTORY_COLUMNS

FECHADO, FUTURO = "2026-11-21", "2026-12-05"
EVENTO = "http://ufcstats.com/event-details/e2111"


def _linha(data, a, b, vencedor=None, **extra):
    r = {c: np.nan for c in HISTORY_COLUMNS}
    r.update({"event_name": f"UFC {data}", "event_date": data, "fighter_a": a,
              "fighter_b": b, "odds_a_decimal": 1.5, "odds_b_decimal": 2.6,
              "model_name": "logreg", "model_prob_a": 0.6, "model_side": a,
              "actual_winner": vencedor})
    r.update(extra)
    return r


@pytest.fixture
def mundo(tmp_path, monkeypatch):
    hist = tmp_path / "prediction_history.csv"
    lutas = tmp_path / "fights.csv"
    monkeypatch.setattr(config, "PREDICTION_HISTORY_CSV", hist)
    monkeypatch.setattr(config, "RAW_FIGHTS_CSV", lutas)
    pd.DataFrame([
        _linha(FECHADO, "Alice Silva", "Bia Costa", "Alice Silva",
               estado_resultado="vencedor"),
        _linha(FECHADO, "Carla Rocha", "Dora Lima", "Dora Lima",
               estado_resultado="vencedor"),
        _linha(FUTURO, "Eva Melo", "Fabi Neri", estado_resultado="aguardando"),
    ]).to_csv(hist, index=False)
    pd.DataFrame([
        {"fight_url": "http://ufcstats.com/fight-details/f1", "event_url": EVENTO,
         "event_date": FECHADO, "fighter_1": "Alice Silva", "fighter_2": "Bia Costa",
         "winner": "Alice Silva"},
        {"fight_url": "http://ufcstats.com/fight-details/f2", "event_url": EVENTO,
         "event_date": FECHADO, "fighter_1": "Dora Lima", "fighter_2": "Carla Rocha",
         "winner": "Dora Lima"},
    ]).to_csv(lutas, index=False)
    return hist


def _ler(p):
    return pd.read_csv(p, dtype=str)


def test_fechamento_grava_evento_e_luta(mundo):
    antes = _ler(mundo)
    n = identidade.gravar_identidade([FECHADO])
    depois = _ler(mundo)

    f = depois[depois.event_date == FECHADO]
    assert (f.event_uid == EVENTO).all()
    assert list(f.fight_uid) == ["http://ufcstats.com/fight-details/f1",
                                 "http://ufcstats.com/fight-details/f2"]
    assert (f.uid_origem == identidade.UID_EXATO).all()
    assert n == 6                                   # 2 linhas x 3 colunas

    # nada fora da identidade das linhas fechadas muda
    mudou = ~((antes == depois) | (antes.isna() & depois.isna()))
    assert set(depois.columns[mudou.any()]) == {"event_uid", "fight_uid", "uid_origem"}
    assert set(depois.loc[mudou.any(axis=1), "event_date"]) == {FECHADO}


def test_data_nao_pedida_fica_intocada(mundo):
    identidade.gravar_identidade([FECHADO])
    futuro = _ler(mundo).query("event_date == @FUTURO").iloc[0]
    assert pd.isna(futuro.event_uid) and pd.isna(futuro.fight_uid)
    assert futuro.estado_resultado == "aguardando"


def test_identidade_ja_gravada_nao_e_reescrita(mundo):
    h = _ler(mundo)
    h.loc[0, ["event_uid", "fight_uid", "uid_origem"]] = ["ev-antigo", "f-antiga",
                                                         identidade.UID_EXATO]
    h.to_csv(mundo, index=False)
    identidade.gravar_identidade([FECHADO])
    linha = _ler(mundo).iloc[0]
    assert (linha.event_uid, linha.fight_uid) == ("ev-antigo", "f-antiga")


def test_segunda_rodada_nao_grava_nada(mundo):
    identidade.gravar_identidade([FECHADO])
    bytes_antes = mundo.read_bytes()
    assert identidade.gravar_identidade([FECHADO]) == 0
    assert mundo.read_bytes() == bytes_antes


def test_evento_fora_da_base_fica_pendente_sem_gravar(mundo):
    bytes_antes = mundo.read_bytes()
    assert identidade.gravar_identidade([FUTURO]) == 0
    assert mundo.read_bytes() == bytes_antes


def test_ciclo_grava_a_identidade_e_a_poe_no_commit_do_fechamento(mundo, monkeypatch):
    """O ramo de fechamento do ciclo, com rede, publicacao e treino falsos e
    a gravacao real: a linha fechada sai com ID e o historico entra no commit
    do fechamento -- nao fica so no disco."""
    import sys
    from types import SimpleNamespace

    from scripts import ciclo_semanal, publish_report
    from src import data_collection, features, fechamento, train, train_method

    git = []

    def fake_git(*args):
        git.append(args)
        return SimpleNamespace(stdout="main", returncode=0)

    nada = lambda *a, **k: None  # noqa: E731
    monkeypatch.setattr(sys, "argv", ["ciclo_semanal", "--no-push", "--sem-testes"])
    monkeypatch.setattr(ciclo_semanal, "_git", fake_git)
    for f in ("download_github_mirror_dataset", "fill_recent_gap_with_browser",
              "merge_manual_recent_fights", "check_data_freshness"):
        monkeypatch.setattr(data_collection, f, nada)
    monkeypatch.setattr(ciclo_semanal, "_eventos_para_fechar",
                        lambda hoje: [(FECHADO, f"UFC {FECHADO}")])
    monkeypatch.setattr(fechamento, "preencher_template", lambda d, dry_run=False:
                        (2, [SimpleNamespace(estado="ok")]))
    monkeypatch.setattr(identidade, "validar_identidade_do_card", nada)
    monkeypatch.setattr(ciclo_semanal, "_card_atual",
                        lambda: {"nome": f"UFC {FUTURO}", "data": FUTURO})
    monkeypatch.setattr(publish_report, "publish", nada)
    monkeypatch.setattr(features, "build_feature_dataset", nada)
    monkeypatch.setattr(train, "train_and_calibrate", nada)
    monkeypatch.setattr(train_method, "train_method", nada)
    monkeypatch.setattr(ciclo_semanal, "_card_vigente", lambda hoje: None)
    monkeypatch.setattr(ciclo_semanal, "_proximo_a_registrar",
                        lambda hoje, dry_run=False: None)

    assert ciclo_semanal.main() == 0

    f = _ler(mundo).query("event_date == @FECHADO")
    assert (f.event_uid == EVENTO).all() and f.fight_uid.notna().all()
    adds = [a for a in git if a[0] == "add"]
    commits = [i for i, a in enumerate(git) if a[0] == "commit"]
    assert any("data/prediction_history.csv" in a for a in adds)
    assert git.index(next(a for a in adds if "data/prediction_history.csv" in a)) < commits[-1]
