import json
import logging
import subprocess
from dataclasses import asdict
from pathlib import Path

from src.domain.entities import RunMetadata

logger = logging.getLogger(__name__)

_RUN_METADATA_FILENAME = "run_metadata.json"


def save_run_metadata(metadata: RunMetadata, run_dir: Path) -> None:
    """Serializa RunMetadata para run_dir/run_metadata.json.

    Cria o diretório ``run_dir`` automaticamente se não existir.

    Args:
        metadata: Instância de ``RunMetadata`` com os dados da run.
        run_dir: Diretório de destino da run (ex.:
            ``data/processed/models/run_20240101_120000``).

    Example:
        save_run_metadata(metadata, Path("data/processed/models/run_20240101_120000"))
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / _RUN_METADATA_FILENAME
    logger.info("Salvando run_metadata em %s", output_path)

    def _default(obj):
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(asdict(metadata), fh, indent=2, ensure_ascii=False, default=_default)
    logger.debug("run_metadata salvo: run_id=%s", metadata.run_id)


def load_run_metadata(run_dir: Path) -> RunMetadata:
    """Carrega run_metadata.json e reconstrói RunMetadata.

    Args:
        run_dir: Diretório da run contendo ``run_metadata.json``.

    Returns:
        Instância de ``RunMetadata`` reconstruída a partir do JSON.

    Raises:
        FileNotFoundError: Se ``run_metadata.json`` não existe em ``run_dir``.

    Example:
        metadata = load_run_metadata(
            Path("data/processed/models/run_20240101_120000")
        )
        print(metadata.run_id)
    """
    run_dir = Path(run_dir)
    metadata_path = run_dir / _RUN_METADATA_FILENAME
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"run_metadata.json não encontrado em: {run_dir}"
        )
    logger.info("Carregando run_metadata de %s", metadata_path)
    with metadata_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return RunMetadata(**data)


def list_runs(models_dir: Path) -> list[dict]:
    """Lista todos os subdiretórios run_* que contêm run_metadata.json.

    Args:
        models_dir: Diretório raiz onde as runs são armazenadas
            (ex.: ``data/processed/models``).

    Returns:
        Lista de dicionários com as chaves ``run_id``, ``timestamp_start``,
        ``auc_roc`` e ``run_dir``, ordenada por ``timestamp_start``
        decrescente (runs mais recentes primeiro). Retorna lista vazia se
        ``models_dir`` não existir ou não contiver runs válidas.

    Example:
        runs = list_runs(Path("data/processed/models"))
        for run in runs:
            print(run["run_id"], run["auc_roc"])
    """
    models_dir = Path(models_dir)
    if not models_dir.exists():
        logger.warning("Diretório de modelos não encontrado: %s", models_dir)
        return []

    runs = []
    for subdir in sorted(models_dir.iterdir()):
        if not subdir.is_dir() or not subdir.name.startswith("run_"):
            continue
        metadata_path = subdir / _RUN_METADATA_FILENAME
        if not metadata_path.exists():
            logger.debug("Subdiretório %s sem run_metadata.json, ignorando", subdir.name)
            continue
        try:
            metadata = load_run_metadata(subdir)
            runs.append(
                {
                    "run_id": metadata.run_id,
                    "timestamp_start": metadata.timestamp_start,
                    "auc_roc": metadata.metrics.get("auc_roc"),
                    "run_dir": str(subdir),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Erro ao carregar run_metadata de %s: %s", subdir, exc)

    runs.sort(key=lambda r: r["timestamp_start"], reverse=True)
    logger.info("Encontradas %d runs em %s", len(runs), models_dir)
    return runs


def compare_runs(run_a_dir: Path, run_b_dir: Path) -> dict:
    """Compara parâmetros e métricas entre duas runs.

    Carrega os ``run_metadata.json`` de ambas as runs e retorna um dicionário
    com as diferenças encontradas em ``config`` e ``metrics``.

    Args:
        run_a_dir: Diretório da primeira run.
        run_b_dir: Diretório da segunda run.

    Returns:
        Dicionário com a estrutura::

            {
                "run_a": str,          # run_id da run A
                "run_b": str,          # run_id da run B
                "config_diff": {       # chaves com valores diferentes em config
                    "<chave>": {"run_a": <valor_a>, "run_b": <valor_b>}
                },
                "metrics_diff": {      # chaves com valores diferentes em metrics
                    "<chave>": {"run_a": <valor_a>, "run_b": <valor_b>}
                },
            }

    Raises:
        FileNotFoundError: Se ``run_metadata.json`` não existe em algum dos
            diretórios fornecidos.

    Example:
        diff = compare_runs(
            Path("data/processed/models/run_20240101_120000"),
            Path("data/processed/models/run_20240102_090000"),
        )
        print(diff["metrics_diff"])
    """
    meta_a = load_run_metadata(Path(run_a_dir))
    meta_b = load_run_metadata(Path(run_b_dir))

    config_diff = _diff_dicts(meta_a.config, meta_b.config)
    metrics_diff = _diff_dicts(meta_a.metrics, meta_b.metrics)

    logger.info(
        "Comparação %s vs %s: %d diffs em config, %d diffs em metrics",
        meta_a.run_id,
        meta_b.run_id,
        len(config_diff),
        len(metrics_diff),
    )
    return {
        "run_a": meta_a.run_id,
        "run_b": meta_b.run_id,
        "config_diff": config_diff,
        "metrics_diff": metrics_diff,
    }


def get_git_hash() -> str:
    """Retorna o hash curto do commit Git atual.

    Executa ``git rev-parse --short HEAD`` via subprocess. Retorna
    ``"unknown"`` se o comando falhar (repositório sem commits, Git não
    instalado, etc.).

    Returns:
        Hash curto do commit atual (ex.: ``"abc1234"``) ou ``"unknown"``
        em caso de falha.

    Example:
        git_hash = get_git_hash()
        print(git_hash)  # "abc1234"
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            git_hash = result.stdout.strip()
            logger.debug("Git hash: %s", git_hash)
            return git_hash
        logger.warning("git rev-parse falhou (returncode=%d): %s", result.returncode, result.stderr.strip())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Não foi possível obter git hash: %s", exc)
    return "unknown"


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------


def _diff_dicts(dict_a: dict, dict_b: dict) -> dict:
    """Retorna as chaves com valores diferentes entre dois dicionários planos.

    Args:
        dict_a: Primeiro dicionário.
        dict_b: Segundo dicionário.

    Returns:
        Dicionário ``{chave: {"run_a": valor_a, "run_b": valor_b}}`` para
        cada chave cujo valor difere entre os dois dicionários. Inclui
        chaves presentes em apenas um dos dicionários (valor ``None`` para
        o ausente).
    """
    all_keys = set(dict_a.keys()) | set(dict_b.keys())
    diff = {}
    for key in all_keys:
        val_a = dict_a.get(key)
        val_b = dict_b.get(key)
        if val_a != val_b:
            diff[key] = {"run_a": val_a, "run_b": val_b}
    return diff
