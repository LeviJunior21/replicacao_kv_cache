# replicacao_kv_cache

- Para rodar sem compressão:
  ```
  CACHE_CONFIGS=full bash scripts/reproduce_fastgen.sh
  ```

  ou

  ```
  python3 scripts/fastgen_prompt_benchmark.py --cache_configs full
  ```

- Para rodar com FastGen/compressão:

  ```
  CACHE_CONFIGS=fastgen bash scripts/reproduce_fastgen.sh
  ```

  ou

  ```
  python3 scripts/fastgen_prompt_benchmark.py --cache_configs fastgen
  ```

- Para comparar os dois, que é o padrão:

  ```
  CACHE_CONFIGS="full fastgen" bash scripts/reproduce_fastgen.sh
  ```

  ou

  ```
  python3 scripts/fastgen_prompt_benchmark.py --cache_configs full fastgen
  ```


Sem compressão, use CACHE_CONFIGS=full:
```
PROMPT="Explique KV cache compression em uma frase." \
MAX_NEW_TOKENS=80 \
CACHE_CONFIGS=full \
bash scripts/reproduce_fastgen.sh
```

Com compressão FastGen:

```
PROMPT="Explique KV cache compression em uma frase." \
MAX_NEW_TOKENS=80 \
CACHE_CONFIGS=fastgen \
bash scripts/reproduce_fastgen.sh
```
