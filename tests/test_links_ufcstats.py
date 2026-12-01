"""
Links do UFCStats saem ABSOLUTOS da coleta (`src/data_collection.py`).

Em dez/2026 o site passou a servir `href="/event-details/..."` em vez da URL
completa. O leitor gravava o href como veio: o navegador recusava abrir
("Cannot navigate to invalid URL") e a comparacao com `event_url` da base
(sempre absoluta) dava "evento novo" para todos os 30 mais recentes. Nada
era coletado -- e o ciclo dizia "base ja esta em dia".
"""
import pytest
from bs4 import BeautifulSoup

from src import data_collection as dc

ID_EVENTO = "cbf69fa846c7e3ee"
ABS = "http://ufcstats.com"


def _lista_eventos(href):
    return BeautifulSoup(f"""
    <table><tr class="b-statistics__table-row">
      <td><a class="b-link" href="{href}">UFC Fight Night</a></td>
    </tr></table>""", "html.parser")


def _pagina_evento(fight_href, f1_href, f2_href):
    cols = "".join("<td class='b-fight-details__table-col'>x</td>" for _ in range(5))
    return BeautifulSoup(f"""
    <h2 class="b-content__title">UFC Fight Night</h2>
    <li class="b-list__box-list-item">Date: November 21, 2026</li>
    <table><tr class="b-fight-details__table-row">
      <td class="b-fight-details__table-col"><a class="b-flag" href="{fight_href}">win</a></td>
      <td class="b-fight-details__table-col">
        <a href="{f1_href}">Alice Silva</a><a href="{f2_href}">Bia Costa</a></td>
      {cols}
      <td class="b-fight-details__table-col">Lightweight</td>
      <td class="b-fight-details__table-col">KO/TKO</td>
      <td class="b-fight-details__table-col">1</td>
      <td class="b-fight-details__table-col">2:00</td>
    </tr></table>""", "html.parser")


@pytest.mark.parametrize("prefixo", ["", ABS])
def test_lista_de_eventos_sai_absoluta(monkeypatch, prefixo):
    monkeypatch.setattr(dc, "_get_soup",
                        lambda url: _lista_eventos(f"{prefixo}/event-details/{ID_EVENTO}"))
    assert dc.list_event_urls() == [f"{ABS}/event-details/{ID_EVENTO}"]


@pytest.mark.parametrize("prefixo", ["", ABS])
def test_luta_e_lutadores_saem_absolutos(monkeypatch, prefixo):
    monkeypatch.setattr(dc, "_get_soup", lambda url: _pagina_evento(
        f"{prefixo}/fight-details/f1", f"{prefixo}/fighter-details/a1",
        f"{prefixo}/fighter-details/b1"))
    lutas = dc.scrape_event(f"{ABS}/event-details/{ID_EVENTO}")
    assert len(lutas) == 1
    luta = lutas[0]
    assert luta["fight_url"] == f"{ABS}/fight-details/f1"
    assert luta["fighter_1_url"] == f"{ABS}/fighter-details/a1"
    assert luta["fighter_2_url"] == f"{ABS}/fighter-details/b1"


@pytest.mark.parametrize("prefixo", ["", ABS])
def test_indice_de_lutadores_sai_absoluto(monkeypatch, prefixo):
    pagina = BeautifulSoup(
        f'<a class="b-link b-link_style_black" href="{prefixo}/fighter-details/a1">A</a>',
        "html.parser")
    monkeypatch.setattr(dc, "_get_soup", lambda url: pagina)
    assert dc.list_fighter_urls() == [f"{ABS}/fighter-details/a1"]
