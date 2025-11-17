# argus_core/mavlink_comms.py
# Funções para comunicação MAVSDK e envio de missão
# PARA EXECUTAR:
#   cd C:/Users/nunos/Desktop/ARGUS
#   python -m argus_core.mavlink_comms

import asyncio
import json
import os
import traceback

try:
    import utm
    from mavsdk import System
    from mavsdk.mission import MissionItem, MissionPlan
    from mavsdk.action import ActionError
    from mavsdk.mission import MissionError
    from mavsdk.telemetry import Health, Position
    import config
except ImportError as e:
    print(f"Erro: Falha ao importar biblioteca necessária: {e}")
    print("Certifique-se que todas as dependências em requirements.txt estão instaladas.")
    raise

async def force_sitl_activity(drone: System):
    """
    Solicita ao SITL uma atualização de posição para garantir que
    começamos a receber telemetria imediatamente.
    """
    try:
        print("⚡ Solicitando atualização de posição ao SITL...")
        await drone.telemetry.set_rate_position(1.0)
        async for pos in drone.telemetry.position():
            print(f"   Posição recebida: lat={pos.latitude_deg:.6f}, "
                  f"lon={pos.longitude_deg:.6f}, "
                  f"alt_rel={pos.relative_altitude_m:.1f}")
            break
    except Exception as e:
        print(f"⚠️ Erro ao forçar atualização de posição: {e}")

async def run_mission_upload_and_start() -> bool:
    """
    Conecta, força telemetria, carrega waypoints, arma e inicia a missão.
    Retorna True em sucesso, False em falha.
    """
    drone = System(
        mavsdk_server_address=config.MAVSDK_SERVER_ADDRESS,
        port=config.MAVSDK_SERVER_PORT
    )

    print(f"Conectando ao backend MAVSDK em {config.MAVSDK_SERVER_ADDRESS}:{config.MAVSDK_SERVER_PORT}...")
    try:
        await drone.connect()
        print("✅ Conectado ao backend MAVSDK com sucesso!")
    except Exception as e:
        print(f"❌ Falha ao conectar ao backend MAVSDK: {e}")
        traceback.print_exc()
        return False

    # Força o SITL a começar a enviar telemetria de posição
    await force_sitl_activity(drone)

    # --- Verificação de Saúde/GPS ---
    print("Aguardando telemetria do veículo (saúde, GPS)...")
    last_health = None
    try:
        async for health in drone.telemetry.health():
            last_health = health
            print(f"   Saúde recebida: GPS={health.is_global_position_ok}, "
                  f"LocalPos={health.is_local_position_ok}, "
                  f"Home={health.is_home_position_ok}, "
                  f"Armable={health.is_armable}")
            if health.is_home_position_ok:
                print("✅ Posição Home OK.")
                break
            await asyncio.sleep(1)

        if last_health and not last_health.is_armable:
            print("Aguardando veículo ficar 'armable'...")
            async for health in drone.telemetry.health():
                last_health = health
                if health.is_armable:
                    print("✅ Veículo está 'armable'.")
                    break
                await asyncio.sleep(1)

    except Exception as e:
        print(f"❌ Erro ao verificar saúde/GPS: {e}")
        traceback.print_exc()
        return False

    # --- Carregar Waypoints ---
    if not os.path.exists(config.WAYPOINTS_JSON_PATH):
        print(f"❌ ERRO: Ficheiro '{config.WAYPOINTS_JSON_PATH}' não encontrado.")
        return False

    print(f"Lendo waypoints do ficheiro '{config.WAYPOINTS_JSON_PATH}'...")
    try:
        with open(config.WAYPOINTS_JSON_PATH, "r") as f:
            waypoints_data = json.load(f)
    except Exception as e:
        print(f"❌ Erro ao ler ficheiro de waypoints: {e}")
        traceback.print_exc()
        return False

    if not waypoints_data:
        print("❌ Erro: nenhum waypoint encontrado no JSON.")
        return False

    # --- Criar Itens da Missão ---
    mission_items = []
    print("Criando itens da missão MAVSDK...")
    for i, wp in enumerate(waypoints_data):
        try:
            lat = wp["latitude"]
            lon = wp["longitude"]
            rel_alt = wp.get("altitude", config.DEFAULT_RELATIVE_ALTITUDE)
            mission_items.append(MissionItem(
                lat,
                lon,
                float(rel_alt),
                float(config.UGV_SPEED),
                True,  # is_fly_through
                float('nan'),  # gimbal_pitch_deg
                float('nan'),  # gimbal_yaw_deg
                MissionItem.CameraAction.NONE,
                float('nan'),  # loiter_time_s
                float('nan'),  # camera_photo_interval_s
                float(config.UGV_ACCEPTANCE_RADIUS),
                float('nan'),  # yaw_deg
                float('nan'),  # camera_photo_distance_m
                MissionItem.VehicleAction.NONE
            ))
        except Exception as e:
            print(f"❌ Erro ao processar waypoint #{i+1}: {e}")
            traceback.print_exc()
            return False

    # --- Enviar Missão ---
    print(f"Enviando plano de missão com {len(mission_items)} itens...")
    try:
        await drone.mission.set_return_to_launch_after_mission(False)

        # CLEAR mission – protegemos o PROTOCOL_ERROR
        try:
            await drone.mission.clear_mission()
        except MissionError as me:
            print(f"⚠️ Falha ao limpar missão anterior (ignorado): {me}")
        except Exception as e:
            print(f"⚠️ Erro inesperado ao limpar missão (ignorado): {e}")

        await asyncio.sleep(0.5)
        await drone.mission.upload_mission(MissionPlan(mission_items))
        print("✅ Missão enviada com sucesso!")
    except Exception as e:
        print(f"❌ Falha ao enviar missão: {e}")
        traceback.print_exc()
        return False

    # --- Armar ---
    print("Armando o veículo...")
    try:
        await drone.action.arm()
        print("🚗 Veículo armado.")
    except Exception as e:
        print(f"❌ Falha ao armar: {e}")
        traceback.print_exc()
        return False

    await asyncio.sleep(1)

    # --- Iniciar Missão ---
    print("Iniciando a missão (modo AUTO)...")
    try:
        await drone.mission.start_mission()
        print("🏁 Missão iniciada!")
    except Exception as e:
        print(f"❌ Falha ao iniciar a missão: {e}")
        traceback.print_exc()
        try:
            await drone.action.disarm()
        except:
            pass
        return False

    # --- Monitorizar progresso ---
    print("Monitorizando progresso...")
    try:
        async for prog in drone.mission.mission_progress():
            print(f"   Waypoint {prog.current+1} de {prog.total}")
            if await drone.mission.is_mission_finished():
                print("✅ Missão concluída!")
                break
    except Exception as e:
        print(f"⚠️ Erro na monitorização: {e}")

    return True

if __name__ == "__main__":
    print("--- EXECUTANDO MAVLINK_COMMS.PY DIRETAMENTE ---")
    waypoints_exist = os.path.exists(config.WAYPOINTS_JSON_PATH)
    print(f"{'✅' if waypoints_exist else '❌'} Waypoints '{config.WAYPOINTS_JSON_PATH}' "
          f"{'encontrados' if waypoints_exist else 'NÃO encontrados'}.")
    success = False
    if waypoints_exist:
        try:
            success = asyncio.run(run_mission_upload_and_start())
        except Exception as e:
            print(f"❌ Erro fatal: {e}")
            traceback.print_exc()
    else:
        print("   -> Gere primeiro o ficheiro de waypoints.")

    print("\n--- FIM DA EXECUÇÃO ---")
    print(f"Resultado: {'SUCESSO' if success else 'FALHA'}")
