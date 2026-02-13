# -*- coding: utf-8 -*-
"""
Módulo 47 - Gerador de Relatórios
Autor: Luiz Tiago Wilcke
Descrição: Gera relatórios em HTML e texto com os resultados
"""

import os
import json
from datetime import datetime
from configuracao import DIRETORIO_RELATORIOS
from logger_sistema import configurar_logger

logger = configurar_logger("GeradorRelatorios")


class GeradorRelatorios:
    """Gera relatórios completos com os resultados."""

    def __init__(self):
        os.makedirs(DIRETORIO_RELATORIOS, exist_ok=True)

    def gerar_relatorio_html(self, resultados, graficos, municipios_previsao=None):
        """Gera relatório HTML completo."""
        html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>Modelo de Previsão de Chuva - Paraná</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background: #f5f5f5; color: #333; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        h1 {{ color: #1565C0; border-bottom: 3px solid #1565C0; padding-bottom: 15px; }}
        h2 {{ color: #1976D2; margin-top: 30px; }}
        h3 {{ color: #1E88E5; }}
        table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 10px 12px; text-align: left; }}
        th {{ background: #1976D2; color: white; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        .metrica {{ display: inline-block; background: #E3F2FD; padding: 10px 20px; margin: 5px; border-radius: 8px; }}
        .metrica strong {{ color: #1565C0; }}
        .grafico {{ margin: 20px 0; text-align: center; }}
        .grafico img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
        .footer {{ text-align: center; color: #888; margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🌧️ Modelo de Previsão de Chuva do Paraná</h1>
    <p><strong>Autor:</strong> Luiz Tiago Wilcke</p>
    <p><strong>Data:</strong> {datetime.now().strftime('%d/%m/%Y %H:%M')}</p>
"""
        # Métricas dos modelos
        if "metricas" in resultados:
            html += "<h2>📊 Métricas dos Modelos</h2>\n<table>\n"
            html += "<tr><th>Modelo</th><th>RMSE</th><th>MAE</th><th>R²</th><th>NSE</th><th>Correlação</th></tr>\n"
            for nome, met in resultados["metricas"].items():
                html += f"<tr><td><strong>{nome}</strong></td>"
                for chave in ["RMSE", "MAE", "R²", "NSE", "Correlação"]:
                    val = met.get(chave, "N/A")
                    html += f"<td>{val}</td>"
                html += "</tr>\n"
            html += "</table>\n"

        # Resumo estatístico
        if "resumo" in resultados:
            r = resultados["resumo"]
            html += "<h2>📈 Resumo Estatístico da Precipitação</h2>\n"
            html += f"<div class='metrica'><strong>Média:</strong> {r.get('media', 0):.2f} mm</div>"
            html += f"<div class='metrica'><strong>Mediana:</strong> {r.get('mediana', 0):.2f} mm</div>"
            html += f"<div class='metrica'><strong>Desvio Padrão:</strong> {r.get('desvio_padrao', 0):.2f} mm</div>"
            html += f"<div class='metrica'><strong>Máximo:</strong> {r.get('maximo', 0):.1f} mm</div>\n"

        # Gráficos
        html += "<h2>📊 Gráficos</h2>\n"
        for grafico in graficos:
            nome = os.path.basename(grafico)
            html += f'<div class="grafico"><img src="{grafico}" alt="{nome}"><p>{nome}</p></div>\n'

        html += """
    <div class="footer">
        <p>Modelo Meteorológico de Previsão de Chuva para o Estado do Paraná</p>
        <p>Autor: Luiz Tiago Wilcke | Gerado automaticamente</p>
    </div>
</div>
</body>
</html>"""

        caminho = os.path.join(DIRETORIO_RELATORIOS, "relatorio_previsao.html")
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(html)
        
        logger.info(f"Relatório HTML gerado: {caminho}")
        return caminho

    def salvar_resultados_json(self, resultados, nome="resultados"):
        """Salva resultados em JSON."""
        caminho = os.path.join(DIRETORIO_RELATORIOS, f"{nome}.json")
        
        def serializar(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            if hasattr(obj, "to_dict"):
                return obj.to_dict()
            if isinstance(obj, (set, frozenset)):
                return list(obj)
            return str(obj)
        
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False, default=serializar)
        
        logger.info(f"Resultados JSON salvos: {caminho}")
        return caminho
