use anyhow::{bail, Context};
use log::*;
use ocl::{flags::DeviceType, Buffer, Device, Platform, ProQue};
use pgp::types::PublicKeyTrait;
use rand::thread_rng;
use std::{
    fs,
    path::Path,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::*,
        Arc, LazyLock,
    },
    thread,
    time::{Duration, Instant},
};
use utils::ARGS;
use utils::*;

mod utils;

struct FoundMatch {
    device_index: usize,
    candidate: VanityCandidate,
    vanity_timestamp: u32,
}

enum WorkerEvent {
    Progress(u64),
    Found(FoundMatch),
    Failed(String),
}

fn resolve_devices(device_list: &utils::DeviceList) -> anyhow::Result<Vec<(usize, Device)>> {
    if ARGS.all_devices {
        let gpus: Vec<(usize, Device)> = device_list
            .iter()
            .enumerate()
            .filter(|(_, d)| d.device_type.contains(DeviceType::GPU))
            .map(|(i, d)| (i, d.device))
            .collect();
        if !gpus.is_empty() {
            return Ok(gpus);
        }
        return Ok(device_list
            .iter()
            .enumerate()
            .map(|(i, d)| (i, d.device))
            .collect());
    }

    if !ARGS.device.is_empty() {
        let mut selected = Vec::with_capacity(ARGS.device.len());
        for &idx in &ARGS.device {
            let info = device_list
                .get(idx)
                .with_context(|| format!("Invalid device ID #{idx} (only {} device(s) found)", device_list.len()))?;
            selected.push((idx, info.device));
        }
        return Ok(selected);
    }

    let first = Device::first(Platform::default())?;
    let idx = device_list
        .iter()
        .position(|d| d.device == first)
        .unwrap_or(0);
    Ok(vec![(idx, first)])
}

fn device_dimension(device: Device, device_index: usize) -> anyhow::Result<usize> {
    match ARGS.thread {
        Some(v) => Ok(v),
        None => match device.info(ocl::core::DeviceInfo::MaxWorkItemSizes)? {
            ocl::core::DeviceInfoResult::MaxWorkItemSizes(wgs) => {
                let dimension = usize::max(wgs[0] * wgs[1], 1048576);
                info!("Device #{device_index} auto set thread: {dimension}");
                Ok(dimension)
            }
            _ => unreachable!(),
        },
    }
}

fn spawn_device_worker(
    device_index: usize,
    device: Device,
    kernel_src: String,
    initial_timestamp: u32,
    stop_flag: Arc<AtomicBool>,
    tx_event: Sender<WorkerEvent>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    let dimension = device_dimension(device, device_index)?;
    let iteration = ARGS.iteration;
    let bench_size = std::cmp::min(
        (dimension * iteration) as u64,
        ARGS.max_time_range.map(|x| x as u64).unwrap_or(u64::MAX),
    );

    let pro_que = ProQue::builder()
        .src(kernel_src)
        .device(device)
        .dims(dimension)
        .build()?;

    let mut init_rng = thread_rng();
    let mut candidate = VanityCandidate::new(
        ARGS.cipher_suite,
        ARGS.user_id.clone(),
        initial_timestamp,
        &mut init_rng,
    );
    let mut hashdata = manually_prepare_sha1(candidate.hashdata());
    let hashdata_len = hashdata.len();

    let buffer_result = Buffer::<u32>::builder()
        .queue(pro_que.queue().clone())
        .len(1)
        .fill_val(0)
        .build()?;

    let buffer_hashdata = Buffer::<u32>::builder()
        .queue(pro_que.queue().clone())
        .len(hashdata_len)
        .build()?;

    let kernel = pro_que
        .kernel_builder("vanity_sha1")
        .arg(&buffer_hashdata)
        .arg(&buffer_result)
        .arg(iteration as u64)
        .arg(ARGS.max_time_range.unwrap_or(0))
        .build()?;

    let handle = thread::spawn(move || {
        let mut rng = thread_rng();
        let mut result_vec = vec![0u32; 1];
        let mut candidate_next = VanityCandidate::new(
            ARGS.cipher_suite,
            ARGS.user_id.clone(),
            initial_timestamp,
            &mut rng,
        );
        let mut hashdata_next = manually_prepare_sha1(candidate_next.hashdata());

        while !stop_flag.load(Ordering::Relaxed) {
            if let Err(err) = buffer_result.cmd().fill(0, None).enq() {
                let _ = tx_event.send(WorkerEvent::Failed(format!("Device #{device_index}: {err}")));
                break;
            }
            if let Err(err) = buffer_hashdata.write(&hashdata).enq() {
                let _ = tx_event.send(WorkerEvent::Failed(format!("Device #{device_index}: {err}")));
                break;
            }
            if let Err(err) = unsafe { kernel.enq() } {
                let _ = tx_event.send(WorkerEvent::Failed(format!("Device #{device_index}: {err}")));
                break;
            }

            // Prepare the following batch candidate on CPU while the GPU runs this batch.
            let prepared_candidate = candidate_next;
            let prepared_hashdata = hashdata_next;
            candidate_next = VanityCandidate::new(
                ARGS.cipher_suite,
                ARGS.user_id.clone(),
                initial_timestamp,
                &mut rng,
            );
            hashdata_next = manually_prepare_sha1(candidate_next.hashdata());

            if let Err(err) = buffer_result.read(&mut result_vec).enq() {
                let _ = tx_event.send(WorkerEvent::Failed(format!("Device #{device_index}: {err}")));
                break;
            }

            let _ = tx_event.send(WorkerEvent::Progress(bench_size));

            if result_vec[0] != 0 {
                let _ = tx_event.send(WorkerEvent::Found(FoundMatch {
                    device_index,
                    candidate,
                    vanity_timestamp: result_vec[0],
                }));
                if ARGS.oneshot {
                    break;
                }
            }

            candidate = prepared_candidate;
            hashdata = prepared_hashdata;
        }
    });

    Ok(handle)
}

fn main() -> anyhow::Result<()> {
    let bars = init_logger();

    debug!("{:#?}", LazyLock::force(&ARGS));

    let device_list = utils::DeviceList::new()?;

    if ARGS.list_device {
        info!("Available OpenCL devices: \n");
        for (i, device) in device_list.iter().enumerate() {
            println!("Device #{i} - {device:?}");
        }
        return Ok(());
    }

    let selected_devices = resolve_devices(&device_list)?;
    for (idx, dev) in &selected_devices {
        info!("Using device #{idx}: {}", dev.name()?);
    }

    let start_timestamp = ARGS
        .start_timestamp
        .unwrap_or_else(|| chrono::Utc::now().timestamp());

    info!(
        "Starting search from {} and going {} in time{}",
        chrono::DateTime::from_timestamp(start_timestamp, 0)
            .unwrap_or_else(chrono::Utc::now)
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        if ARGS.future_timestamp {
            "forward"
        } else {
            "backward"
        },
        if ARGS.max_time_range.is_some() {
            format!(" (up to {} seconds)", ARGS.max_time_range.unwrap())
        } else {
            "".to_string()
        },
    );

    if ARGS.output.is_none() {
        if ARGS.no_secret_key_logging {
            warn!("No output dir given and you disabled secret key logging. You have no chance to save generated vanity keys.");
        } else {
            warn!("No output dir given. Generated vanity keys will not be saved.");
        }
    }

    if let Some(ref output_dir) = ARGS.output {
        if !Path::new(output_dir).exists() {
            warn!("Output directory does not exist, creating it: {output_dir}");
        }
        fs::create_dir_all(output_dir)?;
    }

    let pattern = match &ARGS.pattern {
        Some(pattern) => Some(HashPattern::from_str(pattern)?),
        None => None,
    };

    let (filter, estimate) = match &ARGS.filter {
        Some(filter) => (filter.clone(), None),
        None => match &pattern {
            Some(p) => (p.filter.clone(), Some(p.possibliity)),
            None => bail!("No filter or pattern given"),
        },
    };
    debug!("Filter: {filter}");

    match ARGS.cipher_suite {
        CipherSuite::RSA2048 | CipherSuite::RSA3072 | CipherSuite::RSA4096 => {
            warn!("Generating RSA vanity keys is not recommended. Too slow!")
        }
        _ => (),
    };

    let initial_timestamp = if start_timestamp > u32::MAX as i64 {
        warn!(
            "Timestamp {} is too large for u32, may cause unexpected behavior",
            start_timestamp
        );
        start_timestamp as u32
    } else {
        start_timestamp as u32
    };

    info!(
        "Using base timestamp: {} ({})",
        initial_timestamp,
        chrono::DateTime::from_timestamp(initial_timestamp as i64, 0)
            .unwrap_or_else(chrono::Utc::now)
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
    );

    let mut main_rng = thread_rng();
    let sample_chunk_count = manually_prepare_sha1(
        VanityCandidate::new(
            ARGS.cipher_suite,
            ARGS.user_id.clone(),
            initial_timestamp,
            &mut main_rng,
        )
        .hashdata(),
    )
    .len()
        / 16;

    let kernel_src = std::include_str!("shader.cl").replace(
        "#define __INJECTS__",
        &[
            format!("#define FILTER(h) ({filter})"),
            format!("#define CHUNK ({sample_chunk_count})"),
            format!(
                "#define FUTURE_MODE ({})",
                if ARGS.future_timestamp { 1 } else { 0 }
            ),
        ]
        .join("\n"),
    );

    let stop_flag = Arc::new(AtomicBool::new(false));
    let (tx_event, rx_event) = channel::<WorkerEvent>();

    let mut handles = Vec::with_capacity(selected_devices.len());
    for (idx, device) in selected_devices {
        handles.push(spawn_device_worker(
            idx,
            device,
            kernel_src.clone(),
            initial_timestamp,
            Arc::clone(&stop_flag),
            tx_event.clone(),
        )?);
    }
    drop(tx_event);

    let mut hashed = 0u64;
    let mut start = Instant::now();
    let bar = bars.add(init_progress_bar(estimate));

    loop {
        let event = if let Some(timeout) = ARGS.timeout {
            let elapsed = start.elapsed().as_secs_f64();
            if elapsed > timeout {
                info!("Timeout!");
                stop_flag.store(true, Ordering::SeqCst);
                break;
            }
            match rx_event.recv_timeout(Duration::from_millis(200)) {
                Ok(ev) => ev,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx_event.recv() {
                Ok(ev) => ev,
                Err(_) => break,
            }
        };

        match event {
            WorkerEvent::Progress(delta) => {
                hashed += delta;
                bar.inc(delta);
            }
            WorkerEvent::Found(found) => {
                let vanity_key = found
                    .candidate
                    .finalize(found.vanity_timestamp, &mut main_rng);

                if match &pattern {
                    Some(pattern) => vanity_key.check_pattern(pattern),
                    None => true,
                } {
                    info!("Device #{} found a match!", found.device_index);
                    vanity_key.log_state();

                    let elapsed = start.elapsed().as_secs_f64();
                    match estimate {
                        Some(estimate) => info!(
                            "Hashed: {} ({:.02}x) Time: {:.02}s Speed: {} hash/s",
                            format_number(hashed as f64),
                            (hashed as f64) / estimate,
                            elapsed,
                            format_number((hashed as f64) / elapsed),
                        ),
                        None => info!(
                            "Hashed: {} Time: {:.02}s Speed: {} hash/s",
                            format_number(hashed as f64),
                            elapsed,
                            format_number((hashed as f64) / elapsed),
                        ),
                    }

                    if let Some(ref output_dir) = ARGS.output {
                        fs::write(
                            Path::new(output_dir).join(format!(
                                "{}-sec.asc",
                                hex::encode_upper(vanity_key.secret_key.fingerprint().as_bytes())
                            )),
                            vanity_key.to_armored_string()?,
                        )?;
                    }

                    if ARGS.oneshot {
                        stop_flag.store(true, Ordering::SeqCst);
                        bar.finish();
                        bars.clear()?;
                        break;
                    }

                    hashed = 0;
                    bar.reset();
                    start = Instant::now();
                }
            }
            WorkerEvent::Failed(msg) => {
                stop_flag.store(true, Ordering::SeqCst);
                bail!("{msg}");
            }
        }
    }

    for handle in handles {
        let _ = handle.join();
    }

    Ok(())
}
