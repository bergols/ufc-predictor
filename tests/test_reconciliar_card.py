"""
Reconciliacao de card que mudou depois do registro (`scripts/reconciliar_card`).

Caso de 05/12/2026: o main event Adesanya x Magomedov virou Adesanya x
Kopylov depois do pre-registro. O script so lia a lista de eventos FUTUROS
do UFCStats, entao nao servia depois do evento -- justamente quando o
fechamento precisa da luta retirada marcada. E nao alinhava o titulo: a
linha retirada ficava com o titulo antigo e a data com dois titulos.
"""
from argparse import Namespace
from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
from scripts import reconciliar_card as rc
from src.prediction_history import HISTORY_COLUMNS

DATA = "2026-12-05"
VELHO, NOVO_T = "UFC Fight Night: Adesanya vs Magomedov", "UFC Fight Night: Adesanya vs Kopylov"


def _hist(nome, a, b, p=0.6, estado="aguardando"):
    r = {c: np.nan for c in HISTORY_COLUMNS}
    r.update({"event_name": nome, "event_date": DATA, "fighter_a": a, "fighter_b": b,
              "odds_a_decimal": 1.6, "odds_b_decimal": 2.3, "model_name": "logreg",
              "model_prob_a": p, "model_side": a if p >= .5 else b,
              "estado_resultado": estado})
    return r


@pytest.fixture
def mundo(tmp_path, monkeypatch):
    hist = tmp_path / "prediction_history.csv"
    tmpl = tmp_path / "odds_template.csv"
    base = tmp_path / "fights.csv"
    for nome, p in (("PREDICTION_HISTORY_CSV", hist), ("ODDS_TEMPLATE_CSV", tmpl),
                    ("RAW_FIGHTS_CSV", base)):
        monkeypatch.setattr(config, nome, p)
    pd.DataFrame([
        _hist(VELHO, "Israel Adesanya", "Shara Magomedov", 0.4722),
        _hist(NOVO_T, "Ian Machado Garry", "Yaroslav Amosov", 0.7973),
        _hist(NOVO_T, "Israel Adesanya", "Roman Kopylov", 0.5373),
    ]).to_csv(hist, index=False)
    pd.DataFrame([
        {"fight_id": np.nan, "event_name": VELHO, "event_date": DATA,
         "fighter_a": a, "fighter_b": b, "odds_a_decimal": 1.6,
         "odds_b_decimal": 2.3, "actual_winner": np.nan}
        for a, b, in (("Israel Adesanya", "Shara Magomedov"),
                      ("Ian Machado Garry", "Yaroslav Amosov"))
    ] + [{"fight_id": np.nan, "event_name": NOVO_T, "event_date": DATA,
          "fighter_a": "Israel Adesanya", "fighter_b": "Roman Kopylov",
          "odds_a_decimal": 1.61, "odds_b_decimal": 2.28, "actual_winner": np.nan}]
    ).to_csv(tmpl, index=False)
    # na base o evento ja aconteceu: Magomedov nao lutou
    pd.DataFrame([
        {"event_name": "UFC Fight Night: Adesanya vs. Kopylov", "event_date": DATA,
         "fighter_1": "Roman Kopylov", "fighter_2": "Israel Adesanya"},
        {"event_name": "UFC Fight Night: Adesanya vs. Kopylov", "event_date": DATA,
         "fighter_1": "Ian Machado Garry", "fighter_2": "Yaroslav Amosov"},
    ]).to_csv(base, index=False)
    return Namespace(hist=hist, tmpl=tmpl)


class TestCardDeEventoPassado:
    def test_evento_passado_vem_da_base_sem_rede(self, mundo, monkeypatch):
        import src.card_sources as cs

        def rede(*a, **k):
            raise AssertionError("evento passado nao pode ir a lista de futuros")

        monkeypatch.setattr(cs, "card_do_ufcstats", rede)
        card = rc.card_para_reconciliar(DATA, hoje=date(2026, 12, 8))
        assert sorted(map(sorted, card["lutas"])) == [
            ["Ian Machado Garry", "Yaroslav Amosov"], ["Israel Adesanya", "Roman Kopylov"]]

    def test_evento_passado_fora_da_base_e_erro_explicito(self, mundo):
        pd.DataFrame(columns=["event_name", "event_date", "fighter_1", "fighter_2"]
                     ).to_csv(config.RAW_FIGHTS_CSV, index=False)
        with pytest.raises(RuntimeError, match="ainda nao esta na base"):
            rc.card_para_reconciliar(DATA, hoje=date(2026, 12, 8))

    def test_evento_futuro_continua_no_ufcstats(self, mundo, monkeypatch):
        import src.card_sources as cs
        monkeypatch.setattr(cs, "card_do_ufcstats",
                            lambda d: {"nome": "x", "data": d, "lutas": [("A", "B")]})
        assert rc.card_para_reconciliar(DATA, hoje=date(2026, 12, 3))["lutas"] == [("A", "B")]


class TestAplicar:
    def _aplicar(self, mundo, aplicar=True):
        card = rc.card_para_reconciliar(DATA, hoje=date(2026, 12, 8))
        return rc._reconciliar_sob_trava(Namespace(event_date=DATA, aplicar=aplicar), card)

    def test_relatorio_nao_grava(self, mundo):
        antes = (mundo.hist.read_bytes(), mundo.tmpl.read_bytes())
        assert self._aplicar(mundo, aplicar=False) == 0
        assert (mundo.hist.read_bytes(), mundo.tmpl.read_bytes()) == antes

    def test_luta_retirada_fica_com_a_previsao_e_inelegivel(self, mundo):
        assert self._aplicar(mundo) == 0
        h = pd.read_csv(mundo.hist)
        mag = h[h.fighter_b == "Shara Magomedov"].iloc[0]
        assert mag.estado_resultado == rc.RETIRADO
        assert mag.model_prob_a == pytest.approx(0.4722)
        assert len(h) == 3

    def test_data_fica_com_um_titulo_so_no_historico_e_no_template(self, mundo):
        """O titulo das lutas que estao no card vale para a data inteira --
        inclusive a retirada, senao o evento vira dois agrupamentos."""
        assert self._aplicar(mundo) == 0
        h, t = pd.read_csv(mundo.hist), pd.read_csv(mundo.tmpl)
        assert set(h.event_name) == {NOVO_T}
        assert set(t.event_name) == {NOVO_T}
        assert len(t) == 3                       # a retirada continua no template

    def test_nada_fora_do_titulo_e_do_estado_muda(self, mundo):
        antes = pd.read_csv(mundo.hist, dtype=str)
        self._aplicar(mundo)
        depois = pd.read_csv(mundo.hist, dtype=str)
        mudou = ~((antes == depois) | (antes.isna() & depois.isna()))
        assert set(depois.columns[mudou.any()]) == {"event_name", "estado_resultado"}


class TestDuplicataDeGrafia:
    """12/12/2026: a API grafava "Christopher Ewert" e o UFCStats "Chris
    Ewert". O primeiro registro saiu so_api, sem odd da casa; com o alias, a
    re-publicacao criou a linha ambas. A reconciliacao mantem a ORIGINAL --
    mas tem de levar junto a PROVA da odd e a marca de fonte, senao a luta
    fica bloqueada no painel com a odd na linha."""

    @pytest.fixture
    def dup(self, tmp_path, monkeypatch):
        hist, tmpl = tmp_path / "h.csv", tmp_path / "t.csv"
        monkeypatch.setattr(config, "PREDICTION_HISTORY_CSV", hist)
        monkeypatch.setattr(config, "ODDS_TEMPLATE_CSV", tmpl)
        velha = _hist("UFC 335", "Damian Pinas", "Christopher Ewert", 0.6753)
        velha.update({"event_date": "2026-12-12", "fonte_card": "so_api",
                      "sharp_prob": 0.8907})
        nova = _hist("UFC 335", "Damian Pinas", "Chris Ewert", 0.6753)
        nova.update({"event_date": "2026-12-12", "fonte_card": "ambas",
                     "sharp_prob": 0.8907, "odds_a_tp": 1.10, "odds_b_tp": 6.20,
                     "ref_tp": "tp:1", "ref_tp_b": "tp:2"})
        pd.DataFrame([velha, nova]).to_csv(hist, index=False)
        pd.DataFrame([{"fight_id": np.nan, "event_name": "UFC 335",
                       "event_date": "2026-12-12", "fighter_a": "Damian Pinas",
                       "fighter_b": b, "odds_a_decimal": 1.1, "odds_b_decimal": 6.7,
                       "actual_winner": np.nan}
                      for b in ("Christopher Ewert", "Chris Ewert")]).to_csv(tmpl, index=False)
        card = {"nome": "UFC 335", "data": "2026-12-12",
                "lutas": [("Damian Pinas", "Chris Ewert")]}
        assert rc._reconciliar_sob_trava(
            Namespace(event_date="2026-12-12", aplicar=True), card) == 0
        return pd.read_csv(hist), pd.read_csv(tmpl)

    def test_fica_uma_linha_com_a_grafia_do_ufcstats(self, dup):
        h, t = dup
        assert list(zip(h.fighter_a, h.fighter_b)) == [("Damian Pinas", "Chris Ewert")]
        assert list(t.fighter_b) == ["Chris Ewert"]

    def test_odd_da_casa_vem_com_a_prova_e_a_marca_de_fonte(self, dup):
        h, _ = dup
        r = h.iloc[0]
        assert (r.odds_a_tp, r.odds_b_tp) == (1.10, 6.20)
        assert (r.ref_tp, r.ref_tp_b) == ("tp:1", "tp:2")
        assert r.fonte_card == "ambas"
