use std::{
    ffi::{c_char, c_int, c_uchar, CString},
    path::PathBuf,
    str::Utf8Error,
};
use thiserror::Error;

const MIN_ELEMENT_SIZE: usize = 100;

// https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs
#[repr(C)]
struct HnswIndexPtrFFI {
    _data: [u8; 0],
    _marker: core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>,
}

// Opaque struct for memory buffers
#[repr(C)]
pub struct DataFFI {
    _data: [u8; 0],
    _marker: core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>,
}

// Read-only version of DataFFI
#[repr(C)]
pub struct DataViewFFI {
    _data: [u8; 0],
    _marker: core::marker::PhantomData<(*const u8, core::marker::PhantomPinned)>,
}

#[link(name = "bindings", kind = "static")]
extern "C" {
    fn create_index(space_name: *const c_char, dim: c_int) -> *const HnswIndexPtrFFI;

    fn free_index(index: *const HnswIndexPtrFFI);

    fn init_index(
        index: *const HnswIndexPtrFFI,
        max_elements: usize,
        M: usize,
        ef_construction: usize,
        random_seed: usize,
        allow_replace_deleted: bool,
        is_persistent: bool,
        path: *const c_char,
    );

    fn load_index(
        index: *const HnswIndexPtrFFI,
        path: *const c_char,
        allow_replace_deleted: bool,
        is_persistent_index: bool,
        max_elements: usize,
    );

    fn persist_dirty(index: *const HnswIndexPtrFFI);
    fn persist_dirty_with_journal(index: *const HnswIndexPtrFFI);
    fn write_persist_journal(index: *const HnswIndexPtrFFI);
    fn persist_dirty_with_journal_file(
        index: *const HnswIndexPtrFFI,
        name: *const c_char,
        data: *const u8,
        size: usize,
    );
    fn write_persist_journal_file(
        index: *const HnswIndexPtrFFI,
        name: *const c_char,
        data: *const u8,
        size: usize,
    );
    fn take_persist_journal_file(
        index: *const HnswIndexPtrFFI,
        name: *const c_char,
        data: *const u8,
        size: usize,
    ) -> usize;
    fn copy_taken_persist_journal(index: *const HnswIndexPtrFFI, out: *mut u8);
    fn restore_taken_persist_elements(index: *const HnswIndexPtrFFI);
    #[link_name = "persist_journal_bytes"]
    fn persist_journal_bytes_ffi(path: *const c_char, data: *const u8, size: usize) -> c_int;
    #[link_name = "apply_persist_journal"]
    fn apply_persist_journal_ffi(path: *const c_char) -> c_int;

    fn add_item(index: *const HnswIndexPtrFFI, data: *const f32, id: usize, replace_deleted: bool);
    fn mark_deleted(index: *const HnswIndexPtrFFI, id: usize);
    fn get_item(index: *const HnswIndexPtrFFI, id: usize, data: *mut f32);
    fn get_all_ids_sizes(index: *const HnswIndexPtrFFI, sizes: *mut usize);
    fn get_all_ids(
        index: *const HnswIndexPtrFFI,
        non_deleted_ids: *mut usize,
        deleted_ids: *mut usize,
    );
    fn knn_query(
        index: *const HnswIndexPtrFFI,
        query_vector: *const f32,
        k: usize,
        ids: *mut usize,
        distance: *mut f32,
        allowed_ids: *const usize,
        allowed_ids_length: usize,
        disallowed_ids: *const usize,
        disallowed_ids_length: usize,
    ) -> c_int;
    fn open_fd(index: *const HnswIndexPtrFFI);
    fn close_fd(index: *const HnswIndexPtrFFI);
    fn get_ef(index: *const HnswIndexPtrFFI) -> c_int;
    fn set_ef(index: *const HnswIndexPtrFFI, ef: c_int);
    fn len(index: *const HnswIndexPtrFFI) -> c_int;
    fn len_with_deleted(index: *const HnswIndexPtrFFI) -> c_int;
    fn capacity(index: *const HnswIndexPtrFFI) -> c_int;
    fn resize_index(index: *const HnswIndexPtrFFI, new_size: usize);
    fn get_last_error(index: *const HnswIndexPtrFFI) -> *const c_char;

    // Functions for Rust-managed buffer allocation
    fn get_required_header_size(index: *const HnswIndexPtrFFI) -> usize;
    fn get_required_data_level0_size(index: *const HnswIndexPtrFFI) -> usize;
    fn get_required_length_size(index: *const HnswIndexPtrFFI) -> usize;
    fn get_required_link_list_size(index: *const HnswIndexPtrFFI) -> usize;

    fn create_mutable_hnsw_data(
        header_buffer: *mut c_uchar,
        header_size: usize,
        data_level0_buffer: *mut c_uchar,
        data_level0_size: usize,
        length_buffer: *mut c_uchar,
        length_size: usize,
        link_list_buffer: *mut c_uchar,
        link_list_size: usize,
    ) -> *const DataFFI;
    fn create_hnsw_data_view(
        header_buffer: *const c_uchar,
        header_size: usize,
        data_level0_buffer: *const c_uchar,
        data_level0_size: usize,
        length_buffer: *const c_uchar,
        length_size: usize,
        link_list_buffer: *const c_uchar,
        link_list_size: usize,
    ) -> *const DataViewFFI;
    fn hnsw_data_to_view(hnsw_data: *const DataFFI) -> *const DataViewFFI;

    fn serialize_index_to_hnsw_data(
        index: *const HnswIndexPtrFFI,
        hnsw_data: *const DataFFI,
    ) -> bool;
    fn load_index_from_hnsw_data(
        index: *const HnswIndexPtrFFI,
        buffers: *const DataViewFFI,
        max_elements: usize,
    );
}

#[derive(Error, Debug)]
pub enum HnswError {
    // A generic C++ exception, stores the error message
    #[error("HnswError: `{0}`")]
    FFIException(String),
    #[error(transparent)]
    ErrorStringRead(#[from] Utf8Error),
    #[error("HnswDataError: `{0}`")]
    ErrorHnswData(String),
}

/// The journal that `save_with_journal` keeps in the folder of an index while it writes the files: the name of
/// hnswlib/hnswalg.h, no longer than data_level0.bin, the longest file of an index, so that the journal fits within
/// MAX_PATH on Windows wherever the index does.
pub const PERSIST_JOURNAL_FILE: &str = "journal.bin";

/// What `apply_persist_journal` found in the folder of an index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PersistJournal {
    /// No journal: the last save ended, or none was made with a journal.
    None,
    /// A complete journal: a save was cut after it, and its bytes were written again to the files.
    Applied,
    /// A journal cut while it was written, before the save touched the files: removed.
    Discarded,
}

/// Before the files of the index in `path` are read: the journal of a save that was cut, if any, written again to
/// them, so that they are all of one checkpoint.
pub fn apply_persist_journal(path: &std::path::Path) -> Result<PersistJournal, HnswInitError> {
    let path = path
        .to_str()
        .ok_or_else(|| HnswInitError::InvalidPath("Invalid UTF-8 path".to_string()))?;
    let path = CString::new(path).map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;
    let outcome = unsafe { apply_persist_journal_ffi(path.as_ptr()) };
    read_and_return_hnsw_error(std::ptr::null())?;
    Ok(match outcome {
        1 => PersistJournal::Applied,
        2 => PersistJournal::Discarded,
        _ => PersistJournal::None,
    })
}

/// The second step of a save whose files are written without the lock of the index: the journal taken from it
/// (`HnswIndex::take_persist_journal_file`) written to the folder of the index in `path` and synced, with the folder
/// and the folder above it, then written again to the files, which are synced, and removed. A cut anywhere leaves the
/// index of the save before or of this one, as `save_with_journal_file`. The caller lets one save at a time write the
/// files of an index, and no load read them meanwhile.
pub fn persist_journal_bytes(path: &std::path::Path, journal: &[u8]) -> Result<(), HnswInitError> {
    let path = path
        .to_str()
        .ok_or_else(|| HnswInitError::InvalidPath("Invalid UTF-8 path".to_string()))?;
    let path = CString::new(path).map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;
    unsafe { persist_journal_bytes_ffi(path.as_ptr(), journal.as_ptr(), journal.len()) };
    read_and_return_hnsw_error(std::ptr::null())?;
    Ok(())
}

/// A journal left in the folder of an index, as `persist_journals` reads it without applying it.
#[derive(Clone, Debug, PartialEq)]
pub struct PersistJournalInfo {
    /// The file of the journal in the folder.
    pub name: String,
    /// Whether it is whole: its end and its hash are there, so `apply_persist_journal` would apply it.
    pub complete: bool,
    /// The whole files it carries, by name, with their bytes: for Chroma the ID map of the save.
    pub whole_files: Vec<(String, Vec<u8>)>,
}

/// The journals left in the folder of an index, in the order `apply_persist_journal` applies them, read and not applied:
/// so that the caller can tell whether they are older than the files, saved after them by a program that writes no
/// journal, and then discard them with `discard_persist_journals` instead of applying them.
pub fn persist_journals(path: &std::path::Path) -> Result<Vec<PersistJournalInfo>, HnswInitError> {
    let mut names = Vec::new();
    if path.join(PERSIST_JOURNAL_FILE).is_file() {
        names.push(PERSIST_JOURNAL_FILE.to_string());
    }
    names
        .into_iter()
        .map(|name| {
            let (complete, whole_files) = read_journal(&path.join(&name))
                .map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;
            Ok(PersistJournalInfo {
                name,
                complete,
                whole_files,
            })
        })
        .collect()
}

/// Every journal left in the folder of an index removed, unapplied, each removal made durable.
pub fn discard_persist_journals(path: &std::path::Path) -> Result<(), HnswInitError> {
    for journal in persist_journals(path)? {
        match std::fs::remove_file(path.join(&journal.name)) {
            Ok(()) => sync_folder(path)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(HnswInitError::InvalidPath(e.to_string())),
        }
    }
    Ok(())
}

// The layout of PersistJournalWriter (hnswlib/hnswalg.h): the magic, the version, records of a file, an offset, a size
// and the bytes, then the number of records and the FNV-1a 64 of everything before it, in the byte order of the
// machine. Whole if all of it is there and the hash matches, as persistJournalComplete checks it.
fn read_journal(path: &std::path::Path) -> std::io::Result<(bool, Vec<(String, Vec<u8>)>)> {
    use std::io::Read;
    const MAGIC: &[u8; 8] = b"HNSWJRNL";
    const VERSION: u32 = 2;
    const WHOLE_FILE: u8 = 4;
    let size = std::fs::metadata(path)?.len();
    let mut input = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut hash: u64 = 0xcbf29ce484222325;
    let read = |input: &mut std::io::BufReader<std::fs::File>, buffer: &mut [u8], hash: &mut u64| -> std::io::Result<bool> {
        match input.read_exact(buffer) {
            Ok(()) => {
                for byte in buffer.iter() {
                    *hash = (*hash ^ *byte as u64).wrapping_mul(0x100000001b3);
                }
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    };
    let mut whole_files = Vec::new();
    let head = 8 + 4;
    let end = 16;
    if size < head + end {
        return Ok((false, whole_files));
    }
    let mut magic = [0u8; 8];
    let mut version = [0u8; 4];
    if !read(&mut input, &mut magic, &mut hash)?
        || &magic != MAGIC
        || !read(&mut input, &mut version, &mut hash)?
        || u32::from_ne_bytes(version) != VERSION
    {
        return Ok((false, whole_files));
    }
    let mut position = head;
    let mut records = 0u64;
    let mut piece = vec![0u8; 1 << 20];
    while position < size - end {
        let mut file = [0u8; 1];
        let mut offset = [0u8; 8];
        let mut length = [0u8; 8];
        if size - end - position < 17
            || !read(&mut input, &mut file, &mut hash)?
            || !read(&mut input, &mut offset, &mut hash)?
            || !read(&mut input, &mut length, &mut hash)?
        {
            return Ok((false, whole_files));
        }
        position += 17;
        let (file, offset, length) = (file[0], u64::from_ne_bytes(offset), u64::from_ne_bytes(length));
        if file > WHOLE_FILE || length > size - end - position || (file == WHOLE_FILE && offset > length) {
            return Ok((false, whole_files));
        }
        if file == WHOLE_FILE {
            let mut bytes = vec![0u8; length as usize];
            if !read(&mut input, &mut bytes, &mut hash)? {
                return Ok((false, whole_files));
            }
            let data = bytes.split_off(offset as usize);
            whole_files.push((String::from_utf8_lossy(&bytes).into_owned(), data));
        } else {
            let mut left = length;
            while left > 0 {
                let bytes = left.min(piece.len() as u64) as usize;
                if !read(&mut input, &mut piece[..bytes], &mut hash)? {
                    return Ok((false, whole_files));
                }
                left -= bytes as u64;
            }
        }
        position += length;
        records += 1;
    }
    let mut count = [0u8; 8];
    if !read(&mut input, &mut count, &mut hash)? {
        return Ok((false, whole_files));
    }
    let expected = hash;
    let mut stored = [0u8; 8];
    if input.read_exact(&mut stored).is_err() {
        return Ok((false, whole_files));
    }
    Ok((
        u64::from_ne_bytes(count) == records && u64::from_ne_bytes(stored) == expected,
        whole_files,
    ))
}

// The removal of a file made durable: Windows has no sync of a folder.
fn sync_folder(path: &std::path::Path) -> Result<(), HnswInitError> {
    #[cfg(unix)]
    std::fs::File::open(path)
        .and_then(|folder| folder.sync_all())
        .map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HnswDistanceFunction {
    Euclidean,
    Cosine,
    InnerProduct,
}

impl From<HnswDistanceFunction> for String {
    fn from(df: HnswDistanceFunction) -> Self {
        match df {
            HnswDistanceFunction::Euclidean => "l2".to_string(),
            HnswDistanceFunction::Cosine => "cosine".to_string(),
            HnswDistanceFunction::InnerProduct => "ip".to_string(),
        }
    }
}

#[derive(Error, Debug)]
pub enum HnswInitError {
    #[error("Invalid distance function `{0}`")]
    InvalidDistanceFunction(String),
    #[error("Invalid path `{0}`. Are you sure the path exists?")]
    InvalidPath(String),
    #[error(transparent)]
    Other(#[from] HnswError),
}

pub struct HnswIndex {
    ffi_ptr: *const HnswIndexPtrFFI,
    dimensionality: i32,
}

// Make index sync, we should wrap index so that it is sync in the way we expect but for now this implements the trait
unsafe impl Sync for HnswIndex {}
unsafe impl Send for HnswIndex {}

pub struct HnswIndexLoadConfig {
    pub distance_function: HnswDistanceFunction,
    pub dimensionality: i32,
    pub persist_path: PathBuf,
    pub ef_search: usize,
}

pub struct HnswIndexMemoryLoadConfig {
    pub distance_function: HnswDistanceFunction,
    pub dimensionality: i32,
    pub ef_search: usize,
}

pub struct HnswIndexInitConfig {
    pub distance_function: HnswDistanceFunction,
    pub dimensionality: i32,
    pub persist_path: Option<PathBuf>,
    pub max_elements: usize,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub random_seed: usize,
}

impl HnswIndex {
    pub fn init(config: HnswIndexInitConfig) -> Result<Self, HnswInitError> {
        let distance_function_string: String = config.distance_function.into();
        let space_name = CString::new(distance_function_string)
            .map_err(|e| HnswInitError::InvalidDistanceFunction(e.to_string()))?;

        let ffi_ptr = unsafe { create_index(space_name.as_ptr(), config.dimensionality) };
        read_and_return_hnsw_error(ffi_ptr)?;

        let path = match config.persist_path.clone() {
            Some(path) => path
                .to_str()
                .ok_or_else(|| HnswInitError::InvalidPath("Invalid UTF-8 path".to_string()))?
                .to_string(),
            None => "".to_string(),
        };

        let path = CString::new(path).map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;

        unsafe {
            init_index(
                ffi_ptr,
                // NOTE(sicheng): Avoid init with zero element
                config.max_elements.max(MIN_ELEMENT_SIZE),
                config.m,
                config.ef_construction,
                config.random_seed,
                true,
                config.persist_path.is_some(),
                path.as_ptr(),
            );
        }
        read_and_return_hnsw_error(ffi_ptr)?;

        let hnsw_index = HnswIndex {
            ffi_ptr,
            dimensionality: config.dimensionality,
        };
        hnsw_index.set_ef(config.ef_search)?;
        Ok(hnsw_index)
    }

    pub fn load(config: HnswIndexLoadConfig) -> Result<Self, HnswInitError> {
        let distance_function_string: String = config.distance_function.into();
        let space_name = CString::new(distance_function_string)
            .map_err(|e| HnswInitError::InvalidDistanceFunction(e.to_string()))?;

        let ffi_ptr = unsafe { create_index(space_name.as_ptr(), config.dimensionality) };
        read_and_return_hnsw_error(ffi_ptr)?;

        let path = config
            .persist_path
            .clone()
            .to_str()
            .ok_or_else(|| HnswInitError::InvalidPath("Invalid UTF-8 path".to_string()))?
            .to_string();

        let path = CString::new(path).map_err(|e| HnswInitError::InvalidPath(e.to_string()))?;

        unsafe {
            // NOTE(sicheng): Avoid load with zero element
            load_index(ffi_ptr, path.as_ptr(), true, true, MIN_ELEMENT_SIZE);
        }
        read_and_return_hnsw_error(ffi_ptr)?;

        let hnsw_index = HnswIndex {
            ffi_ptr,
            dimensionality: config.dimensionality,
        };
        hnsw_index.set_ef(config.ef_search)?;
        Ok(hnsw_index)
    }

    pub fn len(&self) -> usize {
        unsafe { len(self.ffi_ptr) as usize }
        // Does not return an error
    }

    pub fn len_with_deleted(&self) -> usize {
        unsafe { len_with_deleted(self.ffi_ptr) as usize }
        // Does not return an error
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dimensionality(&self) -> i32 {
        self.dimensionality
    }

    pub fn capacity(&self) -> usize {
        unsafe { capacity(self.ffi_ptr) as usize }
        // Does not return an error
    }

    pub fn resize(&mut self, new_size: usize) -> Result<(), HnswError> {
        // NOTE(sicheng): Avoid resize to zero element
        unsafe { resize_index(self.ffi_ptr, new_size.max(MIN_ELEMENT_SIZE)) }
        read_and_return_hnsw_error(self.ffi_ptr)
    }

    /// Reopen persistent files, reporting failures without discarding dirty data.
    pub fn open_fd(&self) -> Result<(), HnswError> {
        unsafe { open_fd(self.ffi_ptr) }
        read_and_return_hnsw_error(self.ffi_ptr)
    }

    pub fn close_fd(&self) {
        unsafe { close_fd(self.ffi_ptr) }
    }

    pub fn get_all_ids_sizes(&self) -> Result<Vec<usize>, HnswError> {
        let mut sizes = vec![0usize; 2];
        unsafe { get_all_ids_sizes(self.ffi_ptr, sizes.as_mut_ptr()) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(sizes)
    }

    pub fn get_all_ids(&self) -> Result<(Vec<usize>, Vec<usize>), HnswError> {
        let sizes = self.get_all_ids_sizes()?;
        let mut non_deleted_ids = vec![0usize; sizes[0]];
        let mut deleted_ids = vec![0usize; sizes[1]];
        unsafe {
            get_all_ids(
                self.ffi_ptr,
                non_deleted_ids.as_mut_ptr(),
                deleted_ids.as_mut_ptr(),
            );
        }
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok((non_deleted_ids, deleted_ids))
    }

    pub fn add(&self, id: usize, vector: &[f32]) -> Result<(), HnswError> {
        unsafe { add_item(self.ffi_ptr, vector.as_ptr(), id, true) }
        read_and_return_hnsw_error(self.ffi_ptr)
    }

    pub fn delete(&self, id: usize) -> Result<(), HnswError> {
        unsafe { mark_deleted(self.ffi_ptr, id) }
        read_and_return_hnsw_error(self.ffi_ptr)
    }

    pub fn get(&self, id: usize) -> Result<Option<Vec<f32>>, HnswError> {
        unsafe {
            let mut data: Vec<f32> = vec![0.0f32; self.dimensionality as usize];
            get_item(self.ffi_ptr, id, data.as_mut_ptr());
            read_and_return_hnsw_error(self.ffi_ptr)?;
            Ok(Some(data))
        }
    }

    pub fn query(
        &self,
        vector: &[f32],
        k: usize,
        allowed_ids: &[usize],
        disallowed_ids: &[usize],
    ) -> Result<(Vec<usize>, Vec<f32>), HnswError> {
        let actual_k = std::cmp::min(k, self.len());
        let mut ids = vec![0usize; actual_k];
        let mut distance = vec![0.0f32; actual_k];
        let total_result = unsafe {
            knn_query(
                self.ffi_ptr,
                vector.as_ptr(),
                k,
                ids.as_mut_ptr(),
                distance.as_mut_ptr(),
                allowed_ids.as_ptr(),
                allowed_ids.len(),
                disallowed_ids.as_ptr(),
                disallowed_ids.len(),
            ) as usize
        };
        read_and_return_hnsw_error(self.ffi_ptr)?;

        if total_result < actual_k {
            ids.truncate(total_result);
            distance.truncate(total_result);
        }
        Ok((ids, distance))
    }

    pub fn save(&self) -> Result<(), HnswError> {
        unsafe { persist_dirty(self.ffi_ptr) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    /// `save` with a journal: the bytes it writes go first to a journal, synced, and the files are synced before the
    /// journal is removed, so that a kill in the middle leaves files that `apply_persist_journal` makes whole again.
    pub fn save_with_journal(&self) -> Result<(), HnswError> {
        unsafe { persist_dirty_with_journal(self.ffi_ptr) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    /// The first step of `save_with_journal` alone: the journal of what a save would write now, the files untouched.
    /// For tests and tools that need a save cut after its journal.
    pub fn write_persist_journal(&self) -> Result<(), HnswError> {
        unsafe { write_persist_journal(self.ffi_ptr) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    /// `save_with_journal` with a whole file of the caller, `name` in the folder of the index, in the same journal: the
    /// save of the index and of that file is whole or thrown away. The file is written after the four files of the
    /// index; a kill in the middle leaves the journal, which `apply_persist_journal` writes again to all of them.
    pub fn save_with_journal_file(&self, name: &str, bytes: &[u8]) -> Result<(), HnswError> {
        let name = CString::new(name).map_err(|e| HnswError::FFIException(e.to_string()))?;
        unsafe {
            persist_dirty_with_journal_file(self.ffi_ptr, name.as_ptr(), bytes.as_ptr(), bytes.len())
        };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    /// The first step of `save_with_journal_file` alone, for tests and tools that need a save cut after its journal.
    pub fn write_persist_journal_file(&self, name: &str, bytes: &[u8]) -> Result<(), HnswError> {
        let name = CString::new(name).map_err(|e| HnswError::FFIException(e.to_string()))?;
        unsafe { write_persist_journal_file(self.ffi_ptr, name.as_ptr(), bytes.as_ptr(), bytes.len()) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    /// The first step of a save whose files are written without the lock of the index: the journal of what
    /// `save_with_journal_file` would write now, in memory, and the dirty elements taken from the index, so that the
    /// elements changed from now on go to the next save. Under the lock that writes the index, as a save; the second
    /// step is `persist_journal_bytes`, and `restore_taken_elements` gives the elements back when it failed.
    pub fn take_persist_journal_file(
        &self,
        name: &str,
        bytes: &[u8],
    ) -> Result<Vec<u8>, HnswError> {
        let name = CString::new(name).map_err(|e| HnswError::FFIException(e.to_string()))?;
        let size = unsafe {
            take_persist_journal_file(self.ffi_ptr, name.as_ptr(), bytes.as_ptr(), bytes.len())
        };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        let mut journal = vec![0u8; size];
        unsafe { copy_taken_persist_journal(self.ffi_ptr, journal.as_mut_ptr()) };
        Ok(journal)
    }

    /// The dirty elements of the last journal taken (`take_persist_journal_file`) given back to the next save, after the
    /// write of that journal failed. Under the lock that writes the index.
    pub fn restore_taken_elements(&self) -> Result<(), HnswError> {
        unsafe { restore_taken_persist_elements(self.ffi_ptr) };
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(())
    }

    pub fn get_ef(&self) -> Result<usize, HnswError> {
        let ret_val;
        unsafe { ret_val = get_ef(self.ffi_ptr) as usize }
        read_and_return_hnsw_error(self.ffi_ptr)?;
        Ok(ret_val)
    }

    fn set_ef(&self, ef: usize) -> Result<(), HnswError> {
        unsafe { set_ef(self.ffi_ptr, ef as c_int) }
        read_and_return_hnsw_error(self.ffi_ptr)
    }

    /// Serialize the index to memory buffers with Rust-managed allocation
    pub fn serialize_index_to_hnsw_data(&self) -> Result<HnswData, HnswError> {
        HnswData::new_from_index(self.ffi_ptr)
    }

    /// Load index from memory buffers
    pub fn load_from_hnsw_data(
        config: HnswIndexMemoryLoadConfig,
        load_data: &HnswData,
    ) -> Result<Self, HnswInitError> {
        let distance_function_string: String = config.distance_function.into();
        let space_name = CString::new(distance_function_string)
            .map_err(|e| HnswInitError::InvalidDistanceFunction(e.to_string()))?;

        let ffi_ptr = unsafe { create_index(space_name.as_ptr(), config.dimensionality) };
        read_and_return_hnsw_error(ffi_ptr)?;

        unsafe {
            // NOTE(sicheng): Avoid load with zero element
            load_index_from_hnsw_data(ffi_ptr, load_data.ffi_ptr, MIN_ELEMENT_SIZE);
        }
        read_and_return_hnsw_error(ffi_ptr)?;

        let hnsw_index = HnswIndex {
            ffi_ptr,
            dimensionality: config.dimensionality,
        };
        hnsw_index.set_ef(config.ef_search)?;
        Ok(hnsw_index)
    }
}

/// Safe wrapper for memory buffers containing serialized HNSW index data
pub struct HnswData {
    ffi_ptr: *const DataViewFFI,
    _marker: std::marker::PhantomData<*mut ()>, // Prevents Copy trait

    // Hold Arc references to prevent premature buffer deallocation
    header_buffer: std::sync::Arc<Vec<u8>>,
    data_level0_buffer: std::sync::Arc<Vec<u8>>,
    length_buffer: std::sync::Arc<Vec<u8>>,
    link_list_buffer: std::sync::Arc<Vec<u8>>,
}

unsafe impl Sync for HnswData {}
unsafe impl Send for HnswData {}

impl HnswData {
    /// Create new HnswData with Rust-managed buffers from index serialization
    fn new_from_index(index_ptr: *const HnswIndexPtrFFI) -> Result<Self, HnswError> {
        // Allocate mutable buffers in Rust
        let header_size = unsafe { get_required_header_size(index_ptr) };
        let data_level0_size = unsafe { get_required_data_level0_size(index_ptr) };
        let length_size = unsafe { get_required_length_size(index_ptr) };
        let link_list_size = unsafe { get_required_link_list_size(index_ptr) };

        let mut header_buffer = vec![0u8; header_size];
        let mut data_level0_buffer = vec![0u8; data_level0_size];
        let mut length_buffer = vec![0u8; length_size];
        let mut link_list_buffer = vec![0u8; link_list_size];

        let ffi_ptr = unsafe {
            create_mutable_hnsw_data(
                header_buffer.as_mut_ptr(),
                header_size,
                data_level0_buffer.as_mut_ptr(),
                data_level0_size,
                length_buffer.as_mut_ptr(),
                length_size,
                link_list_buffer.as_mut_ptr(),
                link_list_size,
            )
        };

        read_and_return_hnsw_error(index_ptr)?;

        // Call C++ to serialize directly into our Rust-allocated buffers
        let success = unsafe { serialize_index_to_hnsw_data(index_ptr, ffi_ptr) };

        if !success {
            return Err(HnswError::FFIException(
                "Failed to serialize to external buffers".to_string(),
            ));
        }

        Ok(HnswData {
            ffi_ptr: unsafe { hnsw_data_to_view(ffi_ptr) },
            _marker: std::marker::PhantomData,
            header_buffer: std::sync::Arc::new(header_buffer),
            data_level0_buffer: std::sync::Arc::new(data_level0_buffer),
            length_buffer: std::sync::Arc::new(length_buffer),
            link_list_buffer: std::sync::Arc::new(link_list_buffer),
        })
    }

    /// Create new HnswData from existing Arc buffer pointers
    fn new_from_buffers(
        header_buffer: std::sync::Arc<Vec<u8>>,
        data_level0_buffer: std::sync::Arc<Vec<u8>>,
        length_buffer: std::sync::Arc<Vec<u8>>,
        link_list_buffer: std::sync::Arc<Vec<u8>>,
    ) -> Result<Self, HnswError> {
        // Create HnswData FFI structure and set the buffers
        let ffi_ptr = unsafe {
            create_hnsw_data_view(
                header_buffer.as_ptr(),
                header_buffer.len(),
                data_level0_buffer.as_ptr(),
                data_level0_buffer.len(),
                length_buffer.as_ptr(),
                length_buffer.len(),
                link_list_buffer.as_ptr(),
                link_list_buffer.len(),
            )
        };
        if ffi_ptr.is_null() {
            return Err(HnswError::ErrorHnswData(
                "Failed to create HnswData structure".to_string(),
            ));
        }

        Ok(HnswData {
            ffi_ptr,
            _marker: std::marker::PhantomData,
            header_buffer: header_buffer,
            data_level0_buffer: data_level0_buffer,
            length_buffer: length_buffer,
            link_list_buffer: link_list_buffer,
        })
    }

    /// Get the header buffer as a byte slice
    pub fn header_buffer(&self) -> &[u8] {
        &self.header_buffer
    }

    /// Get the data level 0 buffer as a byte slice
    pub fn data_level0_buffer(&self) -> &[u8] {
        &self.data_level0_buffer
    }

    /// Get the length buffer as a byte slice
    pub fn length_buffer(&self) -> &[u8] {
        &self.length_buffer
    }

    /// Get the link list buffer as a byte slice
    pub fn link_list_buffer(&self) -> &[u8] {
        &self.link_list_buffer
    }

    /// Create a new HnswDataBuilder for safe construction
    pub fn builder() -> HnswDataBuilder {
        HnswDataBuilder::new()
    }
}

/// Builder for safely constructing HnswData instances
pub struct HnswDataBuilder {
    header_buffer: Option<std::sync::Arc<Vec<u8>>>,
    data_level0_buffer: Option<std::sync::Arc<Vec<u8>>>,
    length_buffer: Option<std::sync::Arc<Vec<u8>>>,
    link_list_buffer: Option<std::sync::Arc<Vec<u8>>>,
}

impl HnswDataBuilder {
    pub fn new() -> Self {
        Self {
            header_buffer: None,
            data_level0_buffer: None,
            length_buffer: None,
            link_list_buffer: None,
        }
    }

    pub fn header_buffer(mut self, buffer: std::sync::Arc<Vec<u8>>) -> Self {
        self.header_buffer = Some(buffer);
        self
    }

    pub fn data_level0_buffer(mut self, buffer: std::sync::Arc<Vec<u8>>) -> Self {
        self.data_level0_buffer = Some(buffer);
        self
    }

    pub fn length_buffer(mut self, buffer: std::sync::Arc<Vec<u8>>) -> Self {
        self.length_buffer = Some(buffer);
        self
    }

    pub fn link_list_buffer(mut self, buffer: std::sync::Arc<Vec<u8>>) -> Self {
        self.link_list_buffer = Some(buffer);
        self
    }

    /// Validate that all required buffers are set and non-empty
    fn validate(&self) -> Result<(), HnswError> {
        if self.header_buffer.is_none() {
            return Err(HnswError::ErrorHnswData(
                "Header buffer is required".to_string(),
            ));
        }
        if self.data_level0_buffer.is_none() {
            return Err(HnswError::ErrorHnswData(
                "Data level0 buffer is required".to_string(),
            ));
        }
        if self.length_buffer.is_none() {
            return Err(HnswError::ErrorHnswData(
                "Length buffer is required".to_string(),
            ));
        }
        if self.link_list_buffer.is_none() {
            return Err(HnswError::ErrorHnswData(
                "Link list buffer is required".to_string(),
            ));
        }

        // Check that buffers are not empty
        if self.header_buffer.as_ref().unwrap().is_empty() {
            return Err(HnswError::ErrorHnswData(
                "Header buffer cannot be empty".to_string(),
            ));
        }
        if self.data_level0_buffer.as_ref().unwrap().is_empty() {
            return Err(HnswError::ErrorHnswData(
                "Data level0 buffer cannot be empty".to_string(),
            ));
        }
        if self.length_buffer.as_ref().unwrap().is_empty() {
            return Err(HnswError::ErrorHnswData(
                "Length buffer cannot be empty".to_string(),
            ));
        }

        // It's ok for link list buffer to be empty in an empty index.

        Ok(())
    }

    /// Build the HnswData instance after validating all buffers are set
    pub fn build(self) -> Result<HnswData, HnswError> {
        self.validate()?;

        HnswData::new_from_buffers(
            self.header_buffer.unwrap(),
            self.data_level0_buffer.unwrap(),
            self.length_buffer.unwrap(),
            self.link_list_buffer.unwrap(),
        )
    }
}

impl Default for HnswDataBuilder {
    fn default() -> Self {
        Self::new()
    }
}

fn read_and_return_hnsw_error(ffi_ptr: *const HnswIndexPtrFFI) -> Result<(), HnswError> {
    let err = unsafe { get_last_error(ffi_ptr) };
    if !err.is_null() {
        match unsafe { std::ffi::CStr::from_ptr(err).to_str() } {
            Ok(err_str) => return Err(HnswError::FFIException(err_str.to_string())),
            Err(e) => return Err(HnswError::ErrorStringRead(e)),
        }
    }
    Ok(())
}

impl Drop for HnswIndex {
    fn drop(&mut self) {
        unsafe { free_index(self.ffi_ptr) }
    }
}

#[cfg(test)]
pub mod test {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::Arc;

    use super::*;
    use rand::seq::IteratorRandom;
    use rand::Rng;
    use rayon::prelude::*;
    use rayon::ThreadPoolBuilder;
    use tempfile::tempdir;

    const EPS: f32 = 0.00001;

    fn generate_random_data(n: usize, d: usize) -> Vec<f32> {
        let mut rng: rand::prelude::ThreadRng = rand::thread_rng();
        let mut data = vec![0.0f32; n * d];
        // Generate random data
        for i in 0..n {
            for j in 0..d {
                data[i * d + j] = rng.gen();
            }
        }
        data
    }

    fn index_data_same(index: &HnswIndex, ids: &[usize], data: &[f32], dim: usize) {
        for (i, id) in ids.iter().enumerate() {
            let actual_data = index.get(*id);
            match actual_data {
                Ok(actual_data) => match actual_data {
                    None => panic!("No data found for id: {}", id),
                    Some(actual_data) => {
                        assert_eq!(actual_data.len(), dim);
                        for j in 0..dim {
                            // Floating point epsilon comparison
                            assert!((actual_data[j] - data[i * dim + j]).abs() < EPS);
                        }
                    }
                },
                Err(_) => panic!("Did not expect error"),
            }
        }
    }

    // Saves after every batch, with a load of the index in the middle, leave files that load the same graph as the one
    // in memory: each link list is written at the offset of its element, which the index keeps between saves and
    // computes again after a load.
    #[test]
    fn saves_of_batches_across_a_load_write_each_link_list_at_its_offset() {
        let n: usize = 600;
        let d: usize = 8;
        let data = generate_random_data(n, d);
        let tmp_dir = tempdir().unwrap();
        let path = tmp_dir.path().to_path_buf();
        let load = || {
            HnswIndex::load(HnswIndexLoadConfig {
                distance_function: HnswDistanceFunction::Euclidean,
                dimensionality: d as i32,
                persist_path: path.clone(),
                ef_search: 100,
            })
            .unwrap()
        };
        // m 4 gives elements on upper levels, whose link lists are longer than those of level 0.
        let mut index = HnswIndex::init(HnswIndexInitConfig {
            distance_function: HnswDistanceFunction::Euclidean,
            dimensionality: d as i32,
            max_elements: n,
            m: 4,
            ef_construction: 20,
            ef_search: 100,
            random_seed: 7,
            persist_path: Some(path.clone()),
        })
        .unwrap();
        for batch in 0..6 {
            if batch == 3 {
                index.close_fd();
                index = load();
            }
            for i in batch * 100..(batch + 1) * 100 {
                index.add(i, &data[i * d..(i + 1) * d]).unwrap();
            }
            index.open_fd().unwrap();
            index.save_with_journal().unwrap();
        }
        index.close_fd();
        let loaded = load();
        for i in 0..n {
            let query = &data[i * d..(i + 1) * d];
            assert_eq!(
                index.query(query, 10, &[], &[]).unwrap(),
                loaded.query(query, 10, &[], &[]).unwrap(),
                "element {i}"
            );
        }
    }

    #[test]
    fn it_initializes_and_can_set_get_ef() {
        let n = 1000;
        let d: usize = 960;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function: HnswDistanceFunction::Euclidean,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 10,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });
        match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => {
                assert_eq!(index.get_ef().unwrap(), 10);
                index.set_ef(100).expect("Should not error");
                assert_eq!(index.get_ef().unwrap(), 100);
            }
        }
    }

    #[test]
    fn it_can_add_parallel() {
        let n: usize = 100;
        let d: usize = 960;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function: HnswDistanceFunction::InnerProduct,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let ids: Vec<usize> = (0..n).collect();

        // Add data in parallel, using global pool for testing
        ThreadPoolBuilder::new()
            .num_threads(12)
            .build_global()
            .unwrap();

        let data = generate_random_data(n, d);

        (0..n).into_par_iter().for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        assert_eq!(index.len(), n);

        // Get the data and check it
        index_data_same(&index, &ids, &data, d);
    }

    #[test]
    fn it_can_add_and_basic_query() {
        let n = 1;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };
        assert_eq!(index.get_ef().unwrap(), 100);

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Assert length
        assert_eq!(index.len(), n);

        // Get the data and check it
        index_data_same(&index, &ids, &data, d);

        // Query the data
        let query = &data[0..d];
        let allow_ids = &[];
        let disallow_ids = &[];
        let (ids, distances) = index.query(query, 1, allow_ids, disallow_ids).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(distances.len(), 1);
        assert_eq!(ids[0], 0);
        assert_eq!(distances[0], 0.0);
    }

    #[test]
    fn it_can_add_and_delete() {
        let n = 1000;
        let d = 960;

        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        assert_eq!(index.len(), n);

        // Delete some of the data
        let mut rng = rand::thread_rng();
        let delete_ids: Vec<usize> = (0..n).choose_multiple(&mut rng, n / 20);

        for id in &delete_ids {
            index.delete(*id).expect("Should not error");
        }

        assert_eq!(index.len(), n - delete_ids.len());

        let allow_ids = &[];
        let disallow_ids = &[];
        // Query for the deleted ids and ensure they are not found
        for deleted_id in &delete_ids {
            let target_vector = &data[*deleted_id * d..(*deleted_id + 1) * d];
            let (ids, _) = index
                .query(target_vector, 10, allow_ids, disallow_ids)
                .unwrap();
            for check_deleted_id in &delete_ids {
                assert!(!ids.contains(check_deleted_id));
            }
        }
    }

    fn persistence_fixture(path: &std::path::Path, space: HnswDistanceFunction) -> HnswIndex {
        HnswIndex::init(HnswIndexInitConfig {
            distance_function: space,
            dimensionality: 3,
            max_elements: 100,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(path.to_path_buf()),
        })
        .unwrap()
    }

    fn reload_persistence_fixture(
        path: &std::path::Path,
        space: HnswDistanceFunction,
    ) -> HnswIndex {
        HnswIndex::load(HnswIndexLoadConfig {
            distance_function: space,
            dimensionality: 3,
            persist_path: path.to_path_buf(),
            ef_search: 100,
        })
        .unwrap()
    }

    #[test]
    fn persistence_updates_isolated_vector() {
        for space in [
            HnswDistanceFunction::Euclidean,
            HnswDistanceFunction::Cosine,
        ] {
            let dir = tempdir().unwrap();
            let index = persistence_fixture(dir.path(), space);
            index.add(1, &[1.0, 0.0, 0.0]).unwrap();
            index.save().unwrap();
            for i in 1..20 {
                index.add(1, &[0.0, i as f32, 0.0]).unwrap();
            }
            assert_eq!(index.len_with_deleted(), 1);
            index.save().unwrap();
            index.close_fd();
            drop(index);
            let loaded = reload_persistence_fixture(dir.path(), space);
            assert_eq!(loaded.get(1).unwrap().unwrap(), vec![0.0, 19.0, 0.0]);
        }
    }

    #[test]
    fn persistence_failed_reopen_preserves_pending_update() {
        let dir = tempdir().unwrap();
        let index = persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        index.add(1, &[1.0; 3]).unwrap();
        index.save().unwrap();
        index.close_fd();
        index.add(1, &[2.0; 3]).unwrap();
        let file = dir.path().join("length.bin");
        let backup = dir.path().join("length.backup");
        std::fs::rename(&file, &backup).unwrap();
        assert!(index.open_fd().is_err());
        assert!(index.save().is_err());
        std::fs::rename(&backup, &file).unwrap();
        index.open_fd().unwrap();
        index.save().unwrap();
        index.close_fd();
        drop(index);
        let loaded = reload_persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        assert_eq!(loaded.get(1).unwrap().unwrap(), vec![2.0; 3]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn persistence_failed_write_preserves_pending_update() {
        let dir = tempdir().unwrap();
        let index = persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        index.add(1, &[1.0; 3]).unwrap();
        index.save().unwrap();
        index.close_fd();
        index.add(1, &[2.0; 3]).unwrap();
        let file = dir.path().join("data_level0.bin");
        let backup = dir.path().join("data_level0.backup");
        std::fs::rename(&file, &backup).unwrap();
        std::os::unix::fs::symlink("/dev/full", &file).unwrap();
        index.open_fd().unwrap();
        assert!(index.save().is_err());
        std::fs::remove_file(&file).unwrap();
        std::fs::rename(&backup, &file).unwrap();
        index.open_fd().unwrap();
        index.save().unwrap();
        index.close_fd();
        drop(index);
        let loaded = reload_persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        assert_eq!(loaded.get(1).unwrap().unwrap(), vec![2.0; 3]);
    }

    const INDEX_FILES: [&str; 4] = [
        "header.bin",
        "data_level0.bin",
        "length.bin",
        "link_lists.bin",
    ];

    fn index_files(path: &std::path::Path) -> Vec<Vec<u8>> {
        INDEX_FILES
            .iter()
            .map(|name| std::fs::read(path.join(name)).unwrap())
            .collect()
    }

    fn journal_vector(id: usize, round: usize) -> [f32; 3] {
        [id as f32, (id * 7 % 11) as f32, round as f32]
    }

    // A persistent index with the records 1..=30, saved with a journal; then, in memory only, a resize, 90 records more
    // and 10 of the first ones updated, so that a save writes new elements, changed ones and their neighbors.
    fn journal_fixture(path: &std::path::Path) -> HnswIndex {
        let mut index = persistence_fixture(path, HnswDistanceFunction::Euclidean);
        for id in 1..=30 {
            index.add(id, &journal_vector(id, 0)).unwrap();
        }
        index.save_with_journal().unwrap();
        index.resize(200).unwrap();
        for id in 31..=120 {
            index.add(id, &journal_vector(id, 0)).unwrap();
        }
        for id in 1..=10 {
            index.add(id, &journal_vector(id, 1)).unwrap();
        }
        index
    }

    fn assert_journal_fixture_saved(path: &std::path::Path) {
        let loaded = reload_persistence_fixture(path, HnswDistanceFunction::Euclidean);
        assert_eq!(loaded.len(), 120);
        for id in 1..=120 {
            let round = if id <= 10 { 1 } else { 0 };
            assert_eq!(
                loaded.get(id).unwrap().unwrap(),
                journal_vector(id, round).to_vec()
            );
        }
    }

    // The journal of a save cut by a stop is read without being applied: whole, with the ID map it carries; cut while
    // it was written, not whole. A discard removes it and leaves the files as they are.
    #[test]
    fn a_journal_left_is_read_and_discarded_without_being_applied() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        index
            .write_persist_journal_file("index_metadata.pickle", b"the map of the save")
            .unwrap();
        index.close_fd();
        drop(index);
        let journals = persist_journals(dir.path()).unwrap();
        assert_eq!(
            journals,
            vec![PersistJournalInfo {
                name: PERSIST_JOURNAL_FILE.to_string(),
                complete: true,
                whole_files: vec![(
                    "index_metadata.pickle".to_string(),
                    b"the map of the save".to_vec()
                )],
            }]
        );
        let journal = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), &journal[..journal.len() - 1]).unwrap();
        assert!(!persist_journals(dir.path()).unwrap()[0].complete);
        let files = index_files(dir.path());
        discard_persist_journals(dir.path()).unwrap();
        assert!(persist_journals(dir.path()).unwrap().is_empty());
        assert_eq!(index_files(dir.path()), files);
    }

    #[test]
    fn persistence_journal_is_removed_after_its_save() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        index.save_with_journal().unwrap();
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        index.close_fd();
        drop(index);
        assert_eq!(
            apply_persist_journal(dir.path()).unwrap(),
            PersistJournal::None
        );
        assert_journal_fixture_saved(dir.path());
    }

    // A save of the index cut by a kill after header.bin: the header of the new checkpoint, the other files of the old
    // one. The journal must give the files of the whole save.
    fn assert_journal_mends_a_save_cut_after_its_header(path: &std::path::Path, index: HnswIndex) {
        let old = index_files(path);
        index.write_persist_journal().unwrap();
        index.save().unwrap();
        let new = index_files(path);
        index.close_fd();
        drop(index);
        for (name, bytes) in INDEX_FILES.iter().zip(&old).skip(1) {
            std::fs::write(path.join(name), bytes).unwrap();
        }
        assert_ne!(index_files(path), new);
        assert_eq!(
            apply_persist_journal(path).unwrap(),
            PersistJournal::Applied
        );
        assert_eq!(index_files(path), new);
        assert!(!path.join(PERSIST_JOURNAL_FILE).exists());
    }

    #[test]
    fn persistence_journal_mends_a_save_cut_after_its_header() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        assert_journal_mends_a_save_cut_after_its_header(dir.path(), index);
        assert_journal_fixture_saved(dir.path());
    }

    // New elements far from the saved ones: the save writes them and few others, after elements it leaves as they are,
    // whose link lists come before theirs in link_lists.bin.
    #[test]
    fn persistence_journal_mends_a_save_after_clean_elements() {
        let dir = tempdir().unwrap();
        let index = persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        for id in 1..=60 {
            index.add(id, &journal_vector(id, 0)).unwrap();
        }
        index.save_with_journal().unwrap();
        for id in 61..=70 {
            index.add(id, &[1000.0 + id as f32, 0.0, 0.0]).unwrap();
        }
        assert_journal_mends_a_save_cut_after_its_header(dir.path(), index);
        let loaded = reload_persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        assert_eq!(loaded.len(), 70);
        assert_eq!(loaded.get(70).unwrap().unwrap(), vec![1070.0, 0.0, 0.0]);
    }

    // A kill while a journal is applied leaves it, to be applied again at the next load.
    #[test]
    fn persistence_journal_applied_twice_gives_the_same_files() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        let old = index_files(dir.path());
        index.write_persist_journal().unwrap();
        index.save().unwrap();
        let new = index_files(dir.path());
        index.close_fd();
        drop(index);
        let journal = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        for (name, bytes) in INDEX_FILES.iter().zip(&old) {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        for _ in 0..2 {
            std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), &journal).unwrap();
            assert_eq!(
                apply_persist_journal(dir.path()).unwrap(),
                PersistJournal::Applied
            );
            assert_eq!(index_files(dir.path()), new);
        }
        assert_journal_fixture_saved(dir.path());
    }

    const ID_MAP: &str = "index_metadata.pickle";

    // A save with a whole file of the caller writes it with the index and leaves no journal.
    #[test]
    fn persistence_journal_saves_a_whole_file_with_the_index() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        index.save_with_journal_file(ID_MAP, b"the map of the save").unwrap();
        assert_eq!(std::fs::read(dir.path().join(ID_MAP)).unwrap(), b"the map of the save");
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        index.close_fd();
        drop(index);
        assert_journal_fixture_saved(dir.path());
    }

    // A journal taken in memory is the journal that a save would write to the folder, byte for byte: what the load does
    // with a journal left, whole, cut or damaged, it does with one taken.
    #[test]
    fn a_taken_journal_is_the_journal_of_a_save() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        index
            .write_persist_journal_file(ID_MAP, b"the map of the save")
            .unwrap();
        let written = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        let taken = index
            .take_persist_journal_file(ID_MAP, b"the map of the save")
            .unwrap();
        assert_eq!(taken, written);
    }

    // A save whose files are written without the lock of the index: the journal taken, then the index changed in memory,
    // as by the writes that go on, then the journal written. The files hold the index of the time of the take, with the
    // whole file, and no journal is left.
    #[test]
    fn a_taken_journal_writes_the_index_of_its_take() {
        let dir = tempdir().unwrap();
        let mut index = journal_fixture(dir.path());
        let journal = index
            .take_persist_journal_file(ID_MAP, b"the map of the save")
            .unwrap();
        index.resize(400).unwrap();
        for id in 121..=300 {
            index.add(id, &journal_vector(id, 0)).unwrap();
        }
        for id in 11..=20 {
            index.add(id, &journal_vector(id, 2)).unwrap();
        }
        persist_journal_bytes(dir.path(), &journal).unwrap();
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        assert_eq!(
            std::fs::read(dir.path().join(ID_MAP)).unwrap(),
            b"the map of the save"
        );
        index.close_fd();
        drop(index);
        assert_journal_fixture_saved(dir.path());
    }

    // The elements changed after a take go to the next one: two saves without the lock give the index of the second.
    #[test]
    fn the_elements_changed_after_a_take_go_to_the_next_one() {
        let dir = tempdir().unwrap();
        let mut index = journal_fixture(dir.path());
        let first = index.take_persist_journal_file(ID_MAP, b"first").unwrap();
        index.resize(400).unwrap();
        for id in 121..=300 {
            index.add(id, &journal_vector(id, 0)).unwrap();
        }
        for id in 11..=20 {
            index.add(id, &journal_vector(id, 2)).unwrap();
        }
        persist_journal_bytes(dir.path(), &first).unwrap();
        let second = index.take_persist_journal_file(ID_MAP, b"second").unwrap();
        persist_journal_bytes(dir.path(), &second).unwrap();
        index.close_fd();
        drop(index);
        assert_eq!(std::fs::read(dir.path().join(ID_MAP)).unwrap(), b"second");
        let loaded = reload_persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        assert_eq!(loaded.len(), 300);
        for id in 1..=300 {
            let round = match id {
                1..=10 => 1,
                11..=20 => 2,
                _ => 0,
            };
            assert_eq!(
                loaded.get(id).unwrap().unwrap(),
                journal_vector(id, round).to_vec()
            );
        }
    }

    // A journal taken whose write failed: its elements, given back, go to the next save, which writes the whole index.
    #[test]
    fn the_elements_of_a_failed_write_go_to_the_next_save() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        drop(index.take_persist_journal_file(ID_MAP, b"lost").unwrap());
        index.restore_taken_elements().unwrap();
        let journal = index
            .take_persist_journal_file(ID_MAP, b"the map of the save")
            .unwrap();
        persist_journal_bytes(dir.path(), &journal).unwrap();
        index.close_fd();
        drop(index);
        assert_journal_fixture_saved(dir.path());
    }

    // A save cut after its journal: the index and the whole file come back from the same save, the file written whole
    // over the one of the save before.
    #[test]
    fn persistence_journal_mends_the_index_and_the_whole_file_of_a_cut_save() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        std::fs::write(dir.path().join(ID_MAP), b"the map of the save before, longer than the new one").unwrap();
        let old = index_files(dir.path());
        index.write_persist_journal_file(ID_MAP, b"the map of the save").unwrap();
        index.save().unwrap();
        let new = index_files(dir.path());
        index.close_fd();
        drop(index);
        for (name, bytes) in INDEX_FILES.iter().zip(&old).skip(1) {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        assert_eq!(
            apply_persist_journal(dir.path()).unwrap(),
            PersistJournal::Applied
        );
        assert_eq!(index_files(dir.path()), new);
        assert_eq!(std::fs::read(dir.path().join(ID_MAP)).unwrap(), b"the map of the save");
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        assert_journal_fixture_saved(dir.path());
    }

    // A journal with a whole file, cut while it was written, is removed, and the file of the save before stays.
    #[test]
    fn persistence_journal_cut_while_written_leaves_the_whole_file() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        std::fs::write(dir.path().join(ID_MAP), b"the map of the save before").unwrap();
        index.write_persist_journal_file(ID_MAP, b"the map of the save").unwrap();
        index.close_fd();
        drop(index);
        let journal = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), &journal[..journal.len() - 1]).unwrap();
        assert_eq!(
            apply_persist_journal(dir.path()).unwrap(),
            PersistJournal::Discarded
        );
        assert_eq!(std::fs::read(dir.path().join(ID_MAP)).unwrap(), b"the map of the save before");
    }

    // The FNV-1a 64 of bytes, as the end of a journal holds it.
    fn fnv1a64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ *byte as u64).wrapping_mul(0x100000001b3)
        })
    }

    // A journal of another version is removed as an incomplete one, and the files stay as they are.
    #[test]
    fn persistence_journal_of_another_version_is_removed() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        let old = index_files(dir.path());
        index.write_persist_journal().unwrap();
        index.save().unwrap();
        index.close_fd();
        drop(index);
        let mut journal = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        assert_eq!(journal[8..12], 2u32.to_ne_bytes());
        journal[8..12].copy_from_slice(&1u32.to_ne_bytes());
        let end = journal.len() - 8;
        let hash = fnv1a64(&journal[..end]);
        journal[end..].copy_from_slice(&hash.to_ne_bytes());
        std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), &journal).unwrap();
        for (name, bytes) in INDEX_FILES.iter().zip(&old) {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        assert_eq!(
            apply_persist_journal(dir.path()).unwrap(),
            PersistJournal::Discarded
        );
        assert_eq!(index_files(dir.path()), old);
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
    }

    // A journal cut or damaged while it was written: the save had not touched the files yet.
    #[test]
    fn persistence_journal_cut_while_written_is_removed_and_not_applied() {
        let dir = tempdir().unwrap();
        let index = journal_fixture(dir.path());
        let old = index_files(dir.path());
        index.write_persist_journal().unwrap();
        index.close_fd();
        drop(index);
        let journal = std::fs::read(dir.path().join(PERSIST_JOURNAL_FILE)).unwrap();
        let mut damaged = journal.clone();
        damaged[journal.len() / 2] ^= 1;
        let cuts = [
            journal[..journal.len() - 1].to_vec(),
            journal[..journal.len() - 16].to_vec(),
            journal[..journal.len() / 2].to_vec(),
            journal[..12].to_vec(),
            Vec::new(),
            damaged,
        ];
        for cut in cuts {
            std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), &cut).unwrap();
            assert_eq!(
                apply_persist_journal(dir.path()).unwrap(),
                PersistJournal::Discarded
            );
            assert_eq!(index_files(dir.path()), old);
            assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        }
    }

    #[test]
    fn persistence_new_index_removes_a_journal_left_in_its_folder() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join(PERSIST_JOURNAL_FILE), b"left").unwrap();
        let index = persistence_fixture(dir.path(), HnswDistanceFunction::Euclidean);
        assert!(!dir.path().join(PERSIST_JOURNAL_FILE).exists());
        drop(index);
    }

    // On Windows the files of an index are opened without long paths: the journal fits within MAX_PATH wherever
    // data_level0.bin, the longest name of the four files, does.
    #[test]
    fn persistence_journal_name_is_no_longer_than_the_files_of_an_index() {
        assert!(PERSIST_JOURNAL_FILE.len() <= "data_level0.bin".len());
    }

    #[test]
    fn it_can_persist_and_load() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Persist the index
        let res = index.save();
        if let Err(e) = res {
            panic!("Error saving index: {}", e);
        }

        // Load the index
        let index = HnswIndex::load(HnswIndexLoadConfig {
            distance_function,
            dimensionality: d as i32,
            persist_path: persist_path.to_path_buf(),
            ef_search: 100,
        });

        let index = match index {
            Err(e) => panic!("Error loading index: {}", e),
            Ok(index) => index,
        };
        assert_eq!(index.get_ef().expect("Expected to get ef_search"), 100);

        // Query the data
        let query = &data[0..d];
        let allow_ids = &[];
        let disallow_ids = &[];
        let (ids, distances) = index.query(query, 1, allow_ids, disallow_ids).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(distances.len(), 1);
        assert_eq!(ids[0], 0);
        assert_eq!(distances[0], 0.0);

        // Get the data and check it
        index_data_same(&index, &ids, &data, d);
    }

    #[test]
    fn it_can_persist_and_load_from_memory() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Persist the index
        let res = index.save();
        if let Err(e) = res {
            panic!("Error saving index: {}", e);
        }

        // Load the index from memory instead
        let files = ["header", "data_level0", "length", "link_lists"];
        let ext = "bin";
        let mut src_buffers = Vec::new();

        for file in files {
            let path = persist_path.join(file).with_extension(ext);
            let data = std::fs::read(path).expect("Unable to read file");
            src_buffers.push(Arc::new(data));
        }

        let hnsw_data = HnswDataBuilder::new()
            .header_buffer(src_buffers[0].clone())
            .data_level0_buffer(src_buffers[1].clone())
            .length_buffer(src_buffers[2].clone())
            .link_list_buffer(src_buffers[3].clone())
            .build();

        let index = HnswIndex::load_from_hnsw_data(
            HnswIndexMemoryLoadConfig {
                distance_function,
                dimensionality: d as i32,
                ef_search: 100,
            },
            &hnsw_data.expect("Failed to create HnswData"),
        );

        let index = match index {
            Err(e) => panic!("Error loading index: {}", e),
            Ok(index) => index,
        };
        assert_eq!(index.get_ef().expect("Expected to get ef_search"), 100);

        // Query the data
        let query = &data[0..d];
        let allow_ids = &[];
        let disallow_ids = &[];
        let (ids, distances) = index.query(query, 1, allow_ids, disallow_ids).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(distances.len(), 1);
        assert_eq!(ids[0], 0);
        assert_eq!(distances[0], 0.0);

        // Get the data and check it
        index_data_same(&index, &ids, &data, d);
    }

    #[test]
    fn it_can_serialize_and_deserialize_hnsw_data() {
        let n = 100;
        let d: usize = 128;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();

        // Create and populate original index
        let original_index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 42,
            persist_path: Some(persist_path.to_path_buf()),
        })
        .expect("Failed to create original index");

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        // Add data to original index
        for i in 0..n {
            let data_slice = &data[i * d..(i + 1) * d];
            original_index
                .add(ids[i], data_slice)
                .expect("Should not error");
        }

        // Verify original index has correct data
        assert_eq!(original_index.len(), n);
        index_data_same(&original_index, &ids, &data, d);

        // Serialize to memory buffers
        let hnsw_data = original_index
            .serialize_index_to_hnsw_data()
            .expect("Failed to serialize to memory buffers");

        // Verify buffers are not empty
        assert!(
            !hnsw_data.header_buffer().is_empty(),
            "Header buffer should not be empty"
        );
        assert!(
            !hnsw_data.data_level0_buffer().is_empty(),
            "Data level0 buffer should not be empty"
        );
        assert!(
            !hnsw_data.length_buffer().is_empty(),
            "Length buffer should not be empty"
        );
        assert!(
            !hnsw_data.link_list_buffer().is_empty(),
            "Link list buffer should not be empty"
        );

        // Create new index from memory buffers
        let loaded_index = HnswIndex::load_from_hnsw_data(
            HnswIndexMemoryLoadConfig {
                distance_function,
                dimensionality: d as i32,
                ef_search: 100,
            },
            &hnsw_data,
        )
        .expect("Failed to load from memory buffers");

        // Verify loaded index has same data
        assert_eq!(loaded_index.len(), n);
        index_data_same(&loaded_index, &ids, &data, d);

        // Test querying both indices to ensure they behave the same
        let query_vector = &data[0..d]; // Use first vector as query
        let k = 5;

        let (original_ids, original_distances) = original_index
            .query(query_vector, k, &[], &[])
            .expect("Query should not error");
        let (loaded_ids, loaded_distances) = loaded_index
            .query(query_vector, k, &[], &[])
            .expect("Query should not error");

        // Results should be identical
        assert_eq!(
            original_ids, loaded_ids,
            "Query results should be identical"
        );
        assert_eq!(original_distances.len(), loaded_distances.len());
        for (orig_dist, loaded_dist) in original_distances.iter().zip(loaded_distances.iter()) {
            assert!(
                (orig_dist - loaded_dist).abs() < EPS,
                "Distances should be nearly identical"
            );
        }
    }

    #[test]
    fn it_can_add_and_query_with_allowed_and_disallowed_ids() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Query the data
        let query = &data[0..d];
        let allow_ids = &[0, 2];
        let disallow_ids = &[3];
        let (ids, distances) = index.query(query, 10, allow_ids, disallow_ids).unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(distances.len(), 2);
    }

    #[test]
    fn it_can_resize() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let mut index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(2 * n, d);
        let ids: Vec<usize> = (0..2 * n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });
        assert_eq!(index.capacity(), n);

        // Resize the index to 2*n
        index.resize(2 * n).expect("Should not error");

        assert_eq!(index.len(), n);
        assert_eq!(index.capacity(), 2 * n);

        // Add another n elements from n to 2n
        (n..2 * n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });
    }

    #[test]
    fn it_can_catch_error() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Add more elements than the index can hold
        let data = &data[0..d];
        let res = index.add(n, data);
        match res {
            Err(_) => {}
            Ok(_) => panic!("Expected error"),
        }
    }

    #[test]
    // TODO(rescrv,sicheng):  This test should be re-enabled once we have a way to detect
    // corruption.
    #[ignore]
    fn it_can_detect_corruption() {
        let n = 1000;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        // Persist the index
        let res = index.save();
        if let Err(e) = res {
            panic!("Error saving index: {}", e);
        }

        // Corrupt the linked list
        let link_list_path = persist_path.join("link_lists.bin");
        let mut link_list_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(link_list_path)
            .unwrap();
        link_list_file.write_all(&u32::MAX.to_le_bytes()).unwrap();

        // Load the corrupted index
        let index = HnswIndex::load(HnswIndexLoadConfig {
            distance_function,
            dimensionality: d as i32,
            persist_path: persist_path.to_path_buf(),
            ef_search: 100,
        });

        assert!(index.is_err());
        assert!(index
            .map(|_| ())
            .unwrap_err()
            .to_string()
            .contains("HNSW Integrity failure"))
    }

    #[test]
    fn it_can_resize_correctly() {
        let n: usize = 100;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let mut index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        index.delete(0).unwrap();
        let data = &data[d..2 * d];

        let index_len = index.len_with_deleted();
        let index_capacity = index.capacity();
        if index_len + 1 > index_capacity {
            index.resize(index_capacity * 2).unwrap();
        }
        // this will fail if the index is not resized correctly
        index.add(100, data).unwrap();
    }

    #[test]
    fn it_can_resize_with_floor() {
        let mut n: usize = 0;
        let d: usize = 960;
        let distance_function = HnswDistanceFunction::Euclidean;
        let tmp_dir = tempdir().unwrap();
        let persist_path = tmp_dir.path();
        let index = HnswIndex::init(HnswIndexInitConfig {
            distance_function,
            dimensionality: d as i32,
            max_elements: n,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(persist_path.to_path_buf()),
        });

        let mut index = match index {
            Err(e) => panic!("Error initializing index: {}", e),
            Ok(index) => index,
        };

        n = 10;

        let data: Vec<f32> = generate_random_data(n, d);
        let ids: Vec<usize> = (0..n).collect();

        (0..n).for_each(|i| {
            let data = &data[i * d..(i + 1) * d];
            index.add(ids[i], data).expect("Should not error");
        });

        index.delete(0).unwrap();
        let data = &data[d..2 * d];

        let index_len = index.len_with_deleted();
        let index_capacity = index.capacity();
        if index_len + 1 > index_capacity {
            index.resize(index_capacity * 2).unwrap();
        }
        // this will fail if the index is not resized correctly
        index.add(100, data).unwrap();
    }
}
