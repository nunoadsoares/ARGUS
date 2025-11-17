# argus_core/detection_probability.py
"""
Módulo para o cálculo da função base da Probabilidade de Deteção (Pd).

Este ficheiro foi simplificado e otimizado para servir o módulo 'risk_assessment.py'
vetorizado. Contém apenas a função 'pd_single'.

A função foi "vetorizada", o que significa que foi reescrita para usar as
capacidades da biblioteca NumPy para operar em matrizes inteiras de dados de
uma só vez, em vez de um valor de cada vez. Isto elimina o erro 'ValueError'
e é a chave para o cálculo rápido e otimizado da matriz de risco.
"""
from __future__ import annotations
import numpy as np

# Não são necessárias mais importações como geopandas ou config,
# pois este módulo agora apenas lida com cálculos numéricos puros.


def pd_single(dist: np.ndarray | float, range_m: float, frac: float, power: float) -> np.ndarray | float:
    """
    Calcula a Pd para um único emissor a partir de uma ou mais distâncias.

    Esta versão é VETORIZADA: aceita tanto um único número (float) como
    um array/matriz NumPy de distâncias, retornando um resultado com a mesma forma.

    Args:
        dist (np.ndarray | float): A(s) distância(s) do UGV à ameaça.
        range_m (float): O alcance máximo declarado da ameaça.
        frac (float): A fração do alcance onde a Pd é 1.0 (plateau).
        power (float): O expoente que suaviza a curva de decaimento.

    Returns:
        np.ndarray | float: A(s) probabilidade(s) de deteção calculada(s).
    """
    # Se o alcance for desprezível, retorna um resultado de zeros com a mesma forma que 'dist'.
    # np.zeros_like é uma função NumPy que cria um array de zeros com as mesmas dimensões do input.
    if range_m <= 1e-6:
        return np.zeros_like(dist)

    # Garante que a entrada é um array NumPy para que as operações de matriz funcionem.
    dist = np.asarray(dist, dtype=np.float64)

    # Cria um array de saída com a mesma forma de 'dist', inicializado a zero.
    pd = np.zeros_like(dist, dtype=np.float64)

    # --- Lógica Vetorizada (sem 'if' statements que causem erros em arrays) ---
    inner_range = frac * range_m

    # 1. Máscara para a zona de "plateau" (Pd = 1.0)
    # Cria um array booleano (True/False) para todas as posições onde a distância é <= ao raio interno.
    plateau_mask = dist <= inner_range
    # Atribui 1.0 a todas as posições no array de saída 'pd' onde a máscara é True.
    pd[plateau_mask] = 1.0

    # 2. Máscara para a zona de "decaimento"
    # Cria uma máscara para as posições onde a distância está entre o raio interno e o alcance máximo.
    decay_mask = (dist > inner_range) & (dist < range_m)

    # Executa o cálculo apenas para os elementos que caem dentro da zona de decaimento.
    # np.any() é uma forma eficiente de verificar se a máscara contém algum valor 'True'.
    if np.any(decay_mask):
        # Extrai apenas as distâncias que estão na zona de decaimento para o cálculo.
        dists_in_decay = dist[decay_mask]

        denominator = range_m - inner_range
        # Verifica se o denominador é seguro para evitar divisão por zero.
        if denominator > 1e-6:
            # t é um array contendo o fator normalizado para cada distância no decaimento.
            t = (dists_in_decay - inner_range) / denominator
            # 'base' também é um array.
            base = 1.0 - t * t
            # np.power é a versão vetorizada de '**' e opera em todo o array.
            # np.maximum(0, base) previne erros em operações de raiz com números negativos.
            calculated_pd = np.power(np.maximum(0, base), power)
            # Coloca os valores calculados de volta nas posições corretas do array de saída 'pd'.
            pd[decay_mask] = calculated_pd

    # Para distâncias >= range_m, o valor em 'pd' permanece 0, como foi inicializado.
    return pd

