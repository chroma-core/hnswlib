#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"
#include <atomic>
#include <random>
#include <stdlib.h>
#include <streambuf>
#include <istream>
#include <assert.h>
#include <memory>
#include <string>
#include <unordered_set>
#include <algorithm>
#include <set>
#include <climits>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hnswlib
{
    // The three buffers of an index that grow with it (the base layer, the lengths and the pointers to the upper layers)
    // are mapped from the system on Linux, not taken from malloc. Once glibc has freed a block above its mmap threshold
    // it raises the threshold and serves blocks of that size from its arenas, which keep the memory after the free; an
    // index loaded or resized at every flush then leaves the arenas larger at each flush. A mapping goes back to the
    // system at its free. Elsewhere the buffers stay with malloc.
    namespace index_memory
    {
#if defined(__linux__)
        // The length of the mapping, kept before the buffer; 64 bytes keep the buffer aligned as the mapping is.
        constexpr size_t HEAD = 64;

        inline size_t mappedLength(size_t bytes)
        {
            const size_t page = (size_t)sysconf(_SC_PAGESIZE);
            return (bytes + HEAD + page - 1) / page * page;
        }

        inline void *allocate(size_t bytes)
        {
            const size_t length = mappedLength(bytes);
            void *base = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (base == MAP_FAILED)
                return nullptr;
            *(size_t *)base = length;
            return (char *)base + HEAD;
        }

        inline void *reallocate(void *buffer, size_t bytes)
        {
            if (buffer == nullptr)
                return allocate(bytes);
            char *base = (char *)buffer - HEAD;
            const size_t length = mappedLength(bytes);
            void *moved = mremap(base, *(size_t *)base, length, MREMAP_MAYMOVE);
            if (moved == MAP_FAILED)
                return nullptr;
            *(size_t *)moved = length;
            return (char *)moved + HEAD;
        }

        inline void release(void *buffer)
        {
            if (buffer == nullptr)
                return;
            char *base = (char *)buffer - HEAD;
            munmap(base, *(size_t *)base);
        }
#else
        inline void *allocate(size_t bytes) { return malloc(bytes); }
        inline void *reallocate(void *buffer, size_t bytes) { return realloc(buffer, bytes); }
        inline void release(void *buffer) { free(buffer); }
#endif
    }

    // Bytes that grow, kept in index_memory: the journal of a save built in memory, which can be as large as the index.
    class IndexBytes
    {
    public:
        IndexBytes() {}
        IndexBytes(const IndexBytes &) = delete;
        IndexBytes &operator=(const IndexBytes &) = delete;

        IndexBytes(IndexBytes &&other) : data_(other.data_), size_(other.size_), capacity_(other.capacity_)
        {
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }

        IndexBytes &operator=(IndexBytes &&other)
        {
            if (this != &other)
            {
                index_memory::release(data_);
                data_ = other.data_;
                size_ = other.size_;
                capacity_ = other.capacity_;
                other.data_ = nullptr;
                other.size_ = 0;
                other.capacity_ = 0;
            }
            return *this;
        }

        ~IndexBytes() { index_memory::release(data_); }

        void reserve(size_t capacity)
        {
            if (capacity <= capacity_)
                return;
            char *grown = (char *)index_memory::reallocate(data_, capacity);
            if (grown == nullptr)
                throw std::runtime_error("Not enough memory for the journal of a save");
            data_ = grown;
            capacity_ = capacity;
        }

        void append(const char *data, size_t size)
        {
            if (size == 0)
                return;
            if (size > capacity_ - size_)
                reserve(std::max(size_ + size, 2 * capacity_));
            std::memcpy(data_ + size_, data, size);
            size_ += size;
        }

        const char *data() const { return data_; }
        size_t size() const { return size_; }
        bool empty() const { return size_ == 0; }

    private:
        char *data_ = nullptr;
        size_t size_ = 0;
        size_t capacity_ = 0;
    };

    // A whole file of a save, as its caller holds it: its bytes are copied once, into the journal.
    struct PersistWholeFile
    {
        std::string name;
        const char *data;
        size_t size;
    };

    inline std::vector<PersistWholeFile> persistWholeFiles(const std::vector<std::pair<std::string, std::string>> &whole_files)
    {
        std::vector<PersistWholeFile> files;
        for (const auto &whole : whole_files)
            files.push_back(PersistWholeFile{whole.first, whole.second.data(), whole.second.size()});
        return files;
    }

    #define HEADER_FIELDS(ACTION) \
    ACTION(PERSISTENCE_VERSION) \
    ACTION(offsetLevel0_) \
    ACTION(max_elements_) \
    ACTION(cur_element_count) \
    ACTION(size_data_per_element_) \
    ACTION(label_offset_) \
    ACTION(offsetData_) \
    ACTION(maxlevel_) \
    ACTION(enterpoint_node_) \
    ACTION(maxM_) \
    ACTION(maxM0_) \
    ACTION(M_) \
    ACTION(mult_) \
    ACTION(ef_construction_)
    
    // --- Input Streambuf (read from memory) ---
    class in_membuf : public std::streambuf {
    public:
        in_membuf(const char* data, std::size_t size) {
            char* p = const_cast<char*>(data);
            setg(p, p, p + size);  // set get pointers
        }
    };
    
    // --- Input Stream ---
    class memistream : public std::istream {
     public:
        memistream(const char* data, std::size_t size)
            : std::istream(&buf), buf(data, size) {}
    
     private:
        in_membuf buf;
    };

    struct InputPersistenceStreams {
        std::shared_ptr<std::istream> header_stream;
        std::shared_ptr<std::istream> data_level0_stream;
        std::shared_ptr<std::istream> length_stream;
        std::shared_ptr<std::istream> link_list_stream;
    };

    // --- Memory Buffer Container for Persistence ---
    template <typename BufferType>
    struct HnswData {
        static_assert(
            std::is_same<BufferType, char>::value || std::is_same<BufferType, const char>::value,
            "HnswData BufferType must be char or const char"
        );

        BufferType* header_buffer;
        size_t header_size;
        BufferType* data_level0_buffer;
        size_t data_level0_size;
        BufferType* length_buffer;
        size_t length_size;
        BufferType* link_list_buffer;
        size_t link_list_size;
        
        ~HnswData() {}
        
        // Constructor for external buffers (from Rust)
        HnswData(BufferType* header_buf, size_t header_sz,
                 BufferType* data_level0_buf, size_t data_level0_sz,
                 BufferType* length_buf, size_t length_sz,
                 BufferType* link_list_buf, size_t link_list_sz) 
            : header_buffer(header_buf), header_size(header_sz),
              data_level0_buffer(data_level0_buf), data_level0_size(data_level0_sz),
              length_buffer(length_buf), length_size(length_sz),
              link_list_buffer(link_list_buf), link_list_size(link_list_sz) {}

        const HnswData<const BufferType> *getView() const {
            return reinterpret_cast<const HnswData<const BufferType> *>(this);
        }

        // USED ONLY IN TESTS
        bool matchesWithDirectory(const std::string& directory) const {
            if (header_buffer == nullptr || data_level0_buffer == nullptr || length_buffer == nullptr || link_list_buffer == nullptr) {
                printf("HnswData is not initialized\n");
                return false;
            }

            struct file_test_info {
                const char *filename;
                const BufferType *buffer_ptr;
                size_t buffer_size;
            };

            file_test_info files[] = {
                {"header", header_buffer, header_size},
                {"data_level0", data_level0_buffer, data_level0_size},
                {"length", length_buffer, length_size},
                {"link_lists", link_list_buffer, link_list_size}
            };
            
            for (const auto& file : files) {
                printf("testing %s\n", file.filename);
                std::ifstream file_stream(directory + "/" + file.filename + ".bin");
                if (!file_stream.is_open()) {
                    printf("File %s not found\n", file.filename);
                    return false;
                }

                file_stream.seekg(0, file_stream.end);
                size_t file_size = file_stream.tellg();
                file_stream.seekg(0, file_stream.beg);

                if (file_size != file.buffer_size) {
                    printf("File %s size mismatch %ld != %ld\n", file.filename, file_size, file.buffer_size);
                    return false;
                }

                std::vector<char> file_content(file_size);
                file_stream.read(file_content.data(), file_size);
                file_stream.close();
            
                if (file_content != std::vector<char>(file.buffer_ptr, file.buffer_ptr + file.buffer_size)) {
                    printf("File %s content mismatch\n", file.filename);
                    printf("File content:\n");
                    for (size_t i = 0; i < file_size; i++) {
                        printf("%02x ", file_content[i]);
                    }
                    printf("\n");
                    printf("Buffer content:\n");
                    for (size_t i = 0; i < file.buffer_size; i++) {
                        printf("%02x ", file.buffer_ptr[i]);
                    }
                    printf("\n");
                    return false;
                }
            }

            return true;
        }
    };

    using HnswDataMut = HnswData<char>;
    using HnswDataView = HnswData<const char>;

    typedef unsigned int tableint;
    typedef unsigned int linklistsizeint;
    const int PERSISTENCE_VERSION = 1; // Used by persistent indices to check if the index on disk is compatible with the code

    // The journal of a save (persistDirtyWithJournal): the bytes that persistDirty writes, each with its file and
    // offset, written before persistDirty starts, removed once the four files are written. persistDirty
    // writes the files in place, so a kill in the middle of it leaves files of two checkpoints; applyPersistJournal
    // writes the bytes of the journal again at load. The layout: the magic and the version, then records of a file (an
    // index in PERSIST_JOURNAL_FILES), an offset, a size and the bytes, then the number of records and the FNV-1a 64 of
    // every byte before it. A journal without a valid end was cut while it was written, before persistDirty touched
    // any file: it is removed without being applied. Its name is no longer than data_level0.bin: on Windows the files
    // are opened without long paths, so a folder that holds data_level0.bin within MAX_PATH holds the journal too.
    // A record can also hold a whole file of the caller, as the ID map that goes with the index, so that the save of the
    // index and of that file is whole or thrown away: the file of the record is PERSIST_JOURNAL_WHOLE_FILE, the offset
    // the length of its name, the size that of its name and its bytes, which follow. A journal of another version than
    // PERSIST_JOURNAL_VERSION is removed as an incomplete one.
    const char PERSIST_JOURNAL_FILE[] = "journal.bin";
    const char PERSIST_JOURNAL_MAGIC[8] = {'H', 'N', 'S', 'W', 'J', 'R', 'N', 'L'};
    const uint32_t PERSIST_JOURNAL_VERSION = 2;
    const char *const PERSIST_JOURNAL_FILES[4] = {"header.bin", "data_level0.bin", "length.bin", "link_lists.bin"};
    const uint8_t PERSIST_JOURNAL_HEADER = 0;
    const uint8_t PERSIST_JOURNAL_DATA_LEVEL0 = 1;
    const uint8_t PERSIST_JOURNAL_LENGTH = 2;
    const uint8_t PERSIST_JOURNAL_LINK_LISTS = 3;
    const uint8_t PERSIST_JOURNAL_WHOLE_FILE = 4;
    const size_t PERSIST_JOURNAL_PIECE = 1 << 20;

    enum class PersistJournalOutcome
    {
        None = 0,      // no journal
        Applied = 1,   // a complete journal, written again to the files
        Discarded = 2, // an incomplete journal, removed
    };

    class Fnv1a64
    {
    public:
        void update(const char *data, size_t size)
        {
            for (size_t i = 0; i < size; i++)
                hash_ = (hash_ ^ (unsigned char)data[i]) * 1099511628211ULL;
        }

        uint64_t value() const { return hash_; }

    private:
        uint64_t hash_ = 14695981039346656037ULL;
    };

    // Makes the writes to a file durable: the files of an index are written through streams, which cannot sync.
    inline void syncPersistedFile(const std::string &path)
    {
#ifdef _WIN32
        int fd = _open(path.c_str(), _O_RDWR | _O_BINARY);
        if (fd < 0)
            throw std::runtime_error("Cannot open file to sync: " + path);
        int result = _commit(fd);
        _close(fd);
#else
        int fd = open(path.c_str(), O_RDWR);
        if (fd < 0)
            throw std::runtime_error("Cannot open file to sync: " + path);
        int result = fsync(fd);
        close(fd);
#endif
        if (result != 0)
            throw std::runtime_error("Cannot sync file: " + path);
    }

    // Writes a whole file in place of the one there, its bytes made durable when sync is set. On Windows the path is taken
    // as a long path, so that a file with a longer name than data_level0.bin is written wherever the index is.
    inline void writePersistedWholeFile(const std::string &path, const char *data, size_t size, bool sync = true)
    {
#ifdef _WIN32
        int wide_size = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wide_size <= 0)
            throw std::runtime_error("Cannot convert path: " + path);
        std::wstring wide(wide_size, 0);
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wide[0], wide_size);
        wide.resize(wide_size - 1);
        DWORD full_size = GetFullPathNameW(wide.c_str(), 0, nullptr, nullptr);
        if (full_size == 0)
            throw std::runtime_error("Cannot resolve path: " + path);
        std::wstring full(full_size, 0);
        full_size = GetFullPathNameW(wide.c_str(), full_size, &full[0], nullptr);
        full.resize(full_size);
        const std::wstring prefix = L"\\\\?\\";
        std::wstring long_path = full.rfind(prefix, 0) == 0 ? full : prefix + full;
        HANDLE file = CreateFileW(long_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Cannot open file: " + path);
        DWORD written = 0;
        bool ok = size == 0 || (WriteFile(file, data, (DWORD)size, &written, nullptr) && written == size);
        ok = ok && (!sync || FlushFileBuffers(file));
        CloseHandle(file);
        if (!ok)
            throw std::runtime_error("Cannot write file: " + path);
#else
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0)
            throw std::runtime_error("Cannot open file: " + path);
        size_t done = 0;
        while (done < size)
        {
            ssize_t n = write(fd, data + done, size - done);
            if (n <= 0)
            {
                close(fd);
                throw std::runtime_error("Cannot write file: " + path);
            }
            done += (size_t)n;
        }
        int result = sync ? fsync(fd) : 0;
        int closed = close(fd);
        if (result != 0 || closed != 0)
            throw std::runtime_error("Cannot sync file: " + path);
#endif
    }

    // Makes a file created or removed in a directory durable. Windows has no sync of a directory.
    inline void syncPersistDirectory(const std::string &path)
    {
#ifdef _WIN32
        (void)path;
#else
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("Cannot open directory to sync: " + path);
        int result = fsync(fd);
        close(fd);
        if (result != 0)
            throw std::runtime_error("Cannot sync directory: " + path);
#endif
    }

    inline void removePersistJournal(const std::string &location, bool sync = true)
    {
        std::string path = location + "/" + PERSIST_JOURNAL_FILE;
        if (std::remove(path.c_str()) != 0)
        {
            if (errno == ENOENT)
                return;
            throw std::runtime_error("Cannot remove journal: " + path);
        }
        if (sync)
            syncPersistDirectory(location);
    }

    // Writes a journal through stdio, which can sync it, with the FNV-1a 64 of what it writes.
    class PersistJournalWriter
    {
    public:
        explicit PersistJournalWriter(const std::string &path) : path_(path)
        {
            file_ = std::fopen(path.c_str(), "wb");
            if (file_ == nullptr)
                throw std::runtime_error("Cannot open journal: " + path);
            write(PERSIST_JOURNAL_MAGIC, sizeof(PERSIST_JOURNAL_MAGIC));
            writePOD(PERSIST_JOURNAL_VERSION);
        }

        ~PersistJournalWriter()
        {
            if (file_ != nullptr)
                std::fclose(file_);
        }

        // The head of a record; its size bytes follow with write.
        void record(uint8_t file, uint64_t offset, uint64_t size)
        {
            writePOD(file);
            writePOD(offset);
            writePOD(size);
            records_++;
        }

        // A record of a whole file, its name then its bytes.
        void wholeFile(const std::string &name, const char *data, size_t size)
        {
            record(PERSIST_JOURNAL_WHOLE_FILE, name.size(), name.size() + size);
            write(name.data(), name.size());
            write(data, size);
        }

        void write(const char *data, size_t size)
        {
            if (size != 0 && std::fwrite(data, 1, size, file_) != size)
                throw std::runtime_error("Cannot write journal: " + path_);
            hash_.update(data, size);
        }

        template <typename T>
        void writePOD(const T &value)
        {
            write((const char *)&value, sizeof(T));
        }

        // The end of the journal, then its bytes written, and made durable when sync is set.
        void finish(bool sync = true)
        {
            writePOD(records_);
            uint64_t hash = hash_.value();
            write((const char *)&hash, sizeof(hash));
            if (std::fflush(file_) != 0)
                throw std::runtime_error("Cannot write journal: " + path_);
#ifdef _WIN32
            int synced = sync ? _commit(_fileno(file_)) : 0;
#else
            int synced = sync ? fsync(fileno(file_)) : 0;
#endif
            int closed = std::fclose(file_);
            file_ = nullptr;
            if (synced != 0 || closed != 0)
                throw std::runtime_error("Cannot sync journal: " + path_);
        }

    private:
        std::string path_;
        std::FILE *file_ = nullptr;
        Fnv1a64 hash_;
        uint64_t records_ = 0;
    };

    // A journal of the same layout as PersistJournalWriter's, built in memory: the journal of a save whose files are
    // written later, without the lock of the index (takePersistJournal, persistJournalBytes).
    class PersistJournalBuffer
    {
    public:
        PersistJournalBuffer()
        {
            write(PERSIST_JOURNAL_MAGIC, sizeof(PERSIST_JOURNAL_MAGIC));
            writePOD(PERSIST_JOURNAL_VERSION);
        }

        void record(uint8_t file, uint64_t offset, uint64_t size)
        {
            writePOD(file);
            writePOD(offset);
            writePOD(size);
            records_++;
        }

        void wholeFile(const std::string &name, const char *data, size_t size)
        {
            record(PERSIST_JOURNAL_WHOLE_FILE, name.size(), name.size() + size);
            write(name.data(), name.size());
            write(data, size);
        }

        void write(const char *data, size_t size)
        {
            bytes_.append(data, size);
            hash_.update(data, size);
        }

        template <typename T>
        void writePOD(const T &value)
        {
            write((const char *)&value, sizeof(T));
        }

        // Room for records of this many bytes and for the end, so that the journal is allocated once.
        void reserve(size_t records)
        {
            bytes_.reserve(bytes_.size() + records + sizeof(records_) + sizeof(uint64_t));
        }

        // The end of the journal, and its bytes.
        IndexBytes finish()
        {
            writePOD(records_);
            uint64_t hash = hash_.value();
            write((const char *)&hash, sizeof(hash));
            return std::move(bytes_);
        }

    private:
        IndexBytes bytes_;
        Fnv1a64 hash_;
        uint64_t records_ = 0;
    };

    // The bytes of the records a journal would hold, counted without writing them.
    class PersistJournalLength
    {
    public:
        void record(uint8_t file, uint64_t offset, uint64_t size)
        {
            size_ += sizeof(file) + sizeof(offset) + sizeof(size);
        }

        void wholeFile(const std::string &name, const char *data, size_t size)
        {
            record(PERSIST_JOURNAL_WHOLE_FILE, name.size(), name.size() + size);
            size_ += name.size() + size;
        }

        void write(const char *data, size_t size) { size_ += size; }

        template <typename T>
        void writePOD(const T &value) { size_ += sizeof(T); }

        size_t size() const { return size_; }

    private:
        size_t size_ = 0;
    };

    // Bytes of a journal, read and added to its hash; false at its end.
    inline bool readPersistJournal(std::istream &input, char *data, size_t size, Fnv1a64 &hash)
    {
        input.read(data, size);
        if ((size_t)input.gcount() != size)
            return false;
        hash.update(data, size);
        return true;
    }

    // Whether a journal of size bytes is complete: records up to an end with their number and the FNV-1a 64 of every
    // byte before it.
    inline bool persistJournalComplete(std::istream &input, uint64_t size)
    {
        const uint64_t head = sizeof(PERSIST_JOURNAL_MAGIC) + sizeof(uint32_t);
        const uint64_t record_head = sizeof(uint8_t) + 2 * sizeof(uint64_t);
        const uint64_t end = 2 * sizeof(uint64_t);
        if (size < head + end)
            return false;
        Fnv1a64 hash;
        char magic[sizeof(PERSIST_JOURNAL_MAGIC)];
        uint32_t version;
        if (!readPersistJournal(input, magic, sizeof(magic), hash) ||
            std::memcmp(magic, PERSIST_JOURNAL_MAGIC, sizeof(magic)) != 0 ||
            !readPersistJournal(input, (char *)&version, sizeof(version), hash) || version != PERSIST_JOURNAL_VERSION)
            return false;
        std::vector<char> piece(PERSIST_JOURNAL_PIECE);
        uint64_t position = head;
        uint64_t records = 0;
        while (position < size - end)
        {
            uint8_t file;
            uint64_t offset;
            uint64_t length;
            if (size - end - position < record_head ||
                !readPersistJournal(input, (char *)&file, sizeof(file), hash) ||
                !readPersistJournal(input, (char *)&offset, sizeof(offset), hash) ||
                !readPersistJournal(input, (char *)&length, sizeof(length), hash))
                return false;
            position += record_head;
            if (file > PERSIST_JOURNAL_WHOLE_FILE || length > size - end - position ||
                (file == PERSIST_JOURNAL_WHOLE_FILE && offset > length))
                return false;
            for (uint64_t left = length; left > 0;)
            {
                size_t bytes = (size_t)std::min<uint64_t>(left, piece.size());
                if (!readPersistJournal(input, piece.data(), bytes, hash))
                    return false;
                left -= bytes;
            }
            position += length;
            records++;
        }
        uint64_t count;
        if (!readPersistJournal(input, (char *)&count, sizeof(count), hash))
            return false;
        uint64_t expected = hash.value();
        uint64_t stored;
        input.read((char *)&stored, sizeof(stored));
        return (size_t)input.gcount() == sizeof(stored) && count == records && stored == expected;
    }

    // At load, before the files of the index in location are read: a complete journal written again to them, which
    // are then synced, and removed; an incomplete one only removed. Writing the bytes again is harmless, so a kill
    // while a journal is applied leaves it to be applied at the next load.
    inline PersistJournalOutcome applyPersistJournal(const std::string &location)
    {
        std::string path = location + "/" + PERSIST_JOURNAL_FILE;
        struct stat status;
        if (stat(path.c_str(), &status) != 0)
        {
            if (errno == ENOENT)
                return PersistJournalOutcome::None;
            throw std::runtime_error("Cannot read journal: " + path);
        }
        std::ifstream input(path, std::ios::binary);
        if (!input.is_open())
            throw std::runtime_error("Cannot open journal: " + path);
        input.seekg(0, std::ios::end);
        uint64_t size = (uint64_t)input.tellg();
        input.seekg(0, std::ios::beg);
        if (!persistJournalComplete(input, size))
        {
            input.close();
            removePersistJournal(location);
            return PersistJournalOutcome::Discarded;
        }

        input.clear();
        input.seekg(sizeof(PERSIST_JOURNAL_MAGIC) + sizeof(uint32_t), std::ios::beg);
        std::fstream outputs[4];
        for (int i = 0; i < 4; i++)
        {
            outputs[i].open(location + "/" + PERSIST_JOURNAL_FILES[i], std::ios::in | std::ios::out | std::ios::binary);
            if (!outputs[i].is_open())
                throw std::runtime_error("Cannot open file: " + location + "/" + PERSIST_JOURNAL_FILES[i]);
        }
        std::vector<char> piece(PERSIST_JOURNAL_PIECE);
        std::vector<std::pair<std::string, std::string>> whole_files;
        uint64_t position = sizeof(PERSIST_JOURNAL_MAGIC) + sizeof(uint32_t);
        while (position < size - 2 * sizeof(uint64_t))
        {
            uint8_t file;
            uint64_t offset;
            uint64_t length;
            readBinaryPOD(input, file);
            readBinaryPOD(input, offset);
            readBinaryPOD(input, length);
            position += sizeof(file) + sizeof(offset) + sizeof(length) + length;
            if (file == PERSIST_JOURNAL_WHOLE_FILE)
            {
                std::string name(offset, 0);
                std::string bytes(length - offset, 0);
                input.read(&name[0], name.size());
                input.read(&bytes[0], bytes.size());
                whole_files.emplace_back(std::move(name), std::move(bytes));
                continue;
            }
            outputs[file].seekp(offset, std::ios::beg);
            for (uint64_t left = length; left > 0;)
            {
                size_t bytes = (size_t)std::min<uint64_t>(left, piece.size());
                input.read(piece.data(), bytes);
                outputs[file].write(piece.data(), bytes);
                left -= bytes;
            }
        }
        bool written = input.good();
        for (int i = 0; i < 4; i++)
        {
            outputs[i].flush();
            written = written && outputs[i].good();
            outputs[i].close();
        }
        input.close();
        if (!written)
            throw std::runtime_error("Cannot apply journal: " + path);
        for (int i = 0; i < 4; i++)
            syncPersistedFile(location + "/" + PERSIST_JOURNAL_FILES[i]);
        for (const auto &whole : whole_files)
            writePersistedWholeFile(location + "/" + whole.first, whole.second.data(), whole.second.size());
        if (!whole_files.empty())
            syncPersistDirectory(location);
        removePersistJournal(location);
        return PersistJournalOutcome::Applied;
    }

    // The second step of a save whose files are written without the lock of the index: the journal taken under that
    // lock (takePersistJournal) written to the folder of the index in location and synced, with the folder and the
    // folder above it, then written again to the files, which are synced, and removed, as at load
    // (applyPersistJournal). A cut anywhere leaves the files of the save before with a journal torn, which the load
    // discards, or a whole journal, which the load writes again: the index of the save before or of this one, as
    // persistDirtyWithJournal. Needs no index: the caller lets one save at a time write the files of an index, and no
    // load read them meanwhile.
    inline void persistJournalBytes(const std::string &location, const char *data, size_t size)
    {
        writePersistedWholeFile(location + "/" + PERSIST_JOURNAL_FILE, data, size, true);
        syncPersistDirectory(location);
        size_t parent = location.find_last_of('/');
        if (parent != std::string::npos && parent > 0)
            syncPersistDirectory(location.substr(0, parent));
        if (applyPersistJournal(location) != PersistJournalOutcome::Applied)
            throw std::runtime_error("Cannot apply journal: " + location);
    }

    template <typename dist_t>
    class HierarchicalNSW : public AlgorithmInterface<dist_t>
    {
    public:
        static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
        static const unsigned char DELETE_MARK = 0x01;

        size_t max_elements_{0};
        mutable std::atomic<size_t> cur_element_count{0}; // current number of elements
        size_t size_data_per_element_{0};
        unsigned int size_links_per_element_{0};
        mutable std::atomic<size_t> num_deleted_{0}; // number of deleted elements
        size_t M_{0};
        size_t maxM_{0};
        size_t maxM0_{0};
        size_t ef_construction_{0};
        size_t ef_{0};

        double mult_{0.0}, revSize_{0.0};
        int maxlevel_{0};

        VisitedListPool *visited_list_pool_{nullptr};

        // Locks operations with element by label value
        mutable std::vector<std::mutex> label_op_locks_;

        std::mutex global;
        std::vector<std::mutex> link_list_locks_;

        tableint enterpoint_node_{0};

        size_t size_links_level0_{0};
        size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{0};

        char *data_level0_memory_{nullptr};
        char *length_memory_{nullptr};
        char **linkLists_{nullptr};
        std::vector<int> element_levels_; // keeps level of each element
        // The offset in link_lists.bin of the list of each element counted so far: the lists of all the elements before
        // it, each after its size. The level of an element is fixed when it is added, so these offsets never change;
        // the cache only grows, and a load of the index clears it.
        std::vector<uint64_t> link_list_offsets_;

        size_t data_size_{0};

        DISTFUNC<dist_t> fstdistfunc_;
        void *dist_func_param_{nullptr};

        mutable std::mutex label_lookup_lock; // lock for label_lookup_
        std::unordered_map<labeltype, tableint> label_lookup_;

        std::default_random_engine level_generator_;
        std::default_random_engine update_probability_generator_;

        mutable std::atomic<long> metric_distance_computations{0};
        mutable std::atomic<long> metric_hops{0};

        bool allow_replace_deleted_ = false; // flag to replace deleted elements (marked as deleted) during insertions
        bool normalize_ = false;             // flag to normalize vectors before insertion

        std::mutex deleted_elements_lock;              // lock for deleted_elements
        std::unordered_set<tableint> deleted_elements; // contains internal ids of deleted elements

        bool persist_on_write_ = false;
        std::string persist_location_;
        std::mutex elements_to_persist_lock_;    // lock for elements_to_persist_
        std::set<tableint> elements_to_persist_; // dirty elements to persist
        // The dirty elements of the last journal taken (takePersistJournal), for restoreTakenElements after its write
        // failed; under elements_to_persist_lock_ too.
        std::set<tableint> taken_elements_;
        // File handles for persistence
        std::ofstream output_header_;              // output stream for header
        std::ofstream output_data_level0_;         // output stream for data level 0
        std::ofstream output_length_;              // output stream for length
        std::ofstream output_link_lists_;          // output stream for link lists
        bool _persist_file_handles_opened = false; // flag to check if file handles are opened

        HierarchicalNSW(SpaceInterface<dist_t> *s)
        {
        }

        HierarchicalNSW(
            SpaceInterface<dist_t> *s,
            const std::string &location,
            bool nmslib = false,
            size_t max_elements = 0,
            bool allow_replace_deleted = false,
            bool normalize = false,
            bool persist_on_write = false)
            : allow_replace_deleted_(allow_replace_deleted),
              normalize_(normalize),
              persist_on_write_(persist_on_write),
              persist_location_(location)
        {
            // Persisted indices are stored differently
            if (persist_on_write_)
            {
                loadPersistedIndex(s, max_elements);
            }
            else
            {
                loadIndex(location, s, max_elements);
            }
        }

        HierarchicalNSW(
            SpaceInterface<dist_t> *s,
            const HnswDataView &buffers,
            bool nmslib = false,
            size_t max_elements = 0,
            bool allow_replace_deleted = false,
            bool normalize = false)
            : allow_replace_deleted_(allow_replace_deleted),
              normalize_(normalize),
              persist_on_write_(false),
              persist_location_("")
        {
            loadPersistedIndexFromMemory(s, buffers, max_elements);
        }

        HierarchicalNSW(
            SpaceInterface<dist_t> *s,
            size_t max_elements,
            size_t M = 16,
            size_t ef_construction = 200,
            size_t random_seed = 100,
            bool allow_replace_deleted = false,
            bool normalize = false,
            bool persist_on_write = false,
            const std::string &persist_location = "")
            : link_list_locks_(max_elements),
              label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
              element_levels_(max_elements),
              allow_replace_deleted_(allow_replace_deleted),
              normalize_(normalize),
              persist_on_write_(persist_on_write),
              persist_location_(persist_location)
        {
            max_elements_ = max_elements;
            num_deleted_ = 0;
            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();
            M_ = M;
            maxM_ = M_;
            maxM0_ = M_ * 2;
            ef_construction_ = std::max(ef_construction, M_);
            ef_ = 10;

            level_generator_.seed(random_seed);
            update_probability_generator_.seed(random_seed + 1);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
            offsetData_ = size_links_level0_;
            label_offset_ = size_links_level0_ + data_size_;
            offsetLevel0_ = 0;

            data_level0_memory_ = (char *)index_memory::allocate(max_elements_ * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory");

            length_memory_ = (char *)index_memory::allocate(max_elements_ * sizeof(float));
            if (length_memory_ == nullptr)
                throw std::runtime_error("Not enough memory");

            cur_element_count = 0;

            visited_list_pool_ = new VisitedListPool(1, max_elements);

            // initializations for special treatment of the first node
            enterpoint_node_ = -1;
            maxlevel_ = -1;

            linkLists_ = (char **)index_memory::allocate(sizeof(void *) * max_elements_);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");
            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
            mult_ = 1 / log(1.0 * M_);
            revSize_ = 1.0 / mult_;

            if (persist_on_write_)
            {
                if (persist_location_.empty())
                {
                    throw std::runtime_error("persist_location_ is empty");
                }
                initPersistentIndex();
            }
        }

        ~HierarchicalNSW()
        {
            index_memory::release(data_level0_memory_);
            for (tableint i = 0; i < cur_element_count; i++)
            {
                if (element_levels_[i] > 0)
                    free(linkLists_[i]);
            }
            index_memory::release(linkLists_);
            index_memory::release(length_memory_);
            delete visited_list_pool_;
            closePersistentIndex();
        }

        struct CompareByFirst
        {
            constexpr bool operator()(std::pair<dist_t, tableint> const &a,
                                      std::pair<dist_t, tableint> const &b) const noexcept
            {
                return a.first < b.first;
            }
        };

        void setEf(size_t ef)
        {
            ef_ = ef;
        }

        inline std::mutex &getLabelOpMutex(labeltype label) const
        {
            // calculate hash
            size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
            return label_op_locks_[lock_id];
        }

        inline labeltype getExternalLabel(tableint internal_id) const
        {
            labeltype return_label;
            memcpy(&return_label, (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
            return return_label;
        }

        inline void setExternalLabel(tableint internal_id, labeltype label) const
        {
            memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
        }

        inline labeltype *getExternalLabeLp(tableint internal_id) const
        {
            return (labeltype *)(data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
        }

        inline char *getDataByInternalId(tableint internal_id) const
        {
            return (data_level0_memory_ + internal_id * size_data_per_element_ + offsetData_);
        }

        int getRandomLevel(double reverse_size)
        {
            std::uniform_real_distribution<double> distribution(0.0, 1.0);
            double r = -log(distribution(level_generator_)) * reverse_size;
            return (int)r;
        }

        size_t getMaxElements()
        {
            return max_elements_;
        }

        size_t getCurrentElementCount()
        {
            return cur_element_count;
        }

        size_t getDeletedCount()
        {
            return num_deleted_;
        }

        float normalize_vector(float *data, float *norm_array, size_t dim)
        {
            float norm = 0.0f;
            for (int i = 0; i < dim; i++)
                norm += data[i] * data[i];
            float length = sqrtf(norm);
            norm = 1.0f / (length + 1e-30f);
            for (int i = 0; i < dim; i++)
            {
                norm_array[i] = data[i] * norm;
            }
            return length;
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
        searchBaseLayer(tableint ep_id, const void *data_point, int layer)
        {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

            dist_t lowerBound;
            if (!isMarkedDeleted(ep_id))
            {
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                top_candidates.emplace(dist, ep_id);
                lowerBound = dist;
                candidateSet.emplace(-dist, ep_id);
            }
            else
            {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidateSet.emplace(-lowerBound, ep_id);
            }
            visited_array[ep_id] = visited_array_tag;

            while (!candidateSet.empty())
            {
                std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
                if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_)
                {
                    break;
                }
                candidateSet.pop();

                tableint curNodeNum = curr_el_pair.second;

                std::unique_lock<std::mutex> lock(link_list_locks_[curNodeNum]);

                int *data; // = (int *)(linkList0_ + curNodeNum * size_links_per_element0_);
                if (layer == 0)
                {
                    data = (int *)get_linklist0(curNodeNum);
                }
                else
                {
                    data = (int *)get_linklist(curNodeNum, layer);
                    //                    data = (int *) (linkLists_[curNodeNum] + (layer - 1) * size_links_per_element_);
                }
                size_t size = getListCount((linklistsizeint *)data);
                tableint *datal = (tableint *)(data + 1);
#ifdef USE_SSE
                _mm_prefetch((char *)(visited_array + *(data + 1)), _MM_HINT_T0);
                _mm_prefetch((char *)(visited_array + *(data + 1) + 64), _MM_HINT_T0);
                _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
                _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
#endif

                for (size_t j = 0; j < size; j++)
                {
                    tableint candidate_id = *(datal + j);
//                    if (candidate_id == 0) continue;
#ifdef USE_SSE
                    _mm_prefetch((char *)(visited_array + *(datal + j + 1)), _MM_HINT_T0);
                    _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
#endif
                    if (visited_array[candidate_id] == visited_array_tag)
                        continue;
                    visited_array[candidate_id] = visited_array_tag;
                    char *currObj1 = (getDataByInternalId(candidate_id));

                    dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                    if (top_candidates.size() < ef_construction_ || lowerBound > dist1)
                    {
                        candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(candidateSet.top().second), _MM_HINT_T0);
#endif

                        if (!isMarkedDeleted(candidate_id))
                            top_candidates.emplace(dist1, candidate_id);

                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
            visited_list_pool_->releaseVisitedList(vl);

            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
        searchBaseLayerST(tableint ep_id, const void *data_point, size_t ef, BaseFilterFunctor *isIdAllowed = nullptr) const
        {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            if ((!has_deletions || !isMarkedDeleted(ep_id)) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))
            {
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            }
            else
            {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;

            while (!candidate_set.empty())
            {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if ((-current_node_pair.first) > lowerBound &&
                    (top_candidates.size() == ef || (!isIdAllowed && !has_deletions)))
                {
                    break;
                }
                candidate_set.pop();

                tableint current_node_id = current_node_pair.second;
                int *data = (int *)get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint *)data);
                //                bool cur_node_deleted = isMarkedDeleted(current_node_id);
                if (collect_metrics)
                {
                    metric_hops++;
                    metric_distance_computations += size;
                }

#ifdef USE_SSE
                _mm_prefetch((char *)(visited_array + *(data + 1)), _MM_HINT_T0);
                _mm_prefetch((char *)(visited_array + *(data + 1) + 64), _MM_HINT_T0);
                _mm_prefetch(data_level0_memory_ + (*(data + 1)) * size_data_per_element_ + offsetData_, _MM_HINT_T0);
                _mm_prefetch((char *)(data + 2), _MM_HINT_T0);
#endif

                for (size_t j = 1; j <= size; j++)
                {
                    int candidate_id = *(data + j);
//                    if (candidate_id == 0) continue;
#ifdef USE_SSE
                    _mm_prefetch((char *)(visited_array + *(data + j + 1)), _MM_HINT_T0);
                    _mm_prefetch(data_level0_memory_ + (*(data + j + 1)) * size_data_per_element_ + offsetData_,
                                 _MM_HINT_T0); ////////////
#endif
                    if (!(visited_array[candidate_id] == visited_array_tag))
                    {
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);

                        if (top_candidates.size() < ef || lowerBound > dist)
                        {
                            candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
                            _mm_prefetch(data_level0_memory_ + candidate_set.top().second * size_data_per_element_ +
                                             offsetLevel0_, ///////////
                                         _MM_HINT_T0);      ////////////////////////
#endif

                            if ((!has_deletions || !isMarkedDeleted(candidate_id)) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(candidate_id))))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }

            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        void getNeighborsByHeuristic2(
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
            const size_t M)
        {
            if (top_candidates.size() < M)
            {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0)
            {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }

            while (queue_closest.size())
            {
                if (return_list.size() >= M)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                for (std::pair<dist_t, tableint> second_pair : return_list)
                {
                    dist_t curdist =
                        fstdistfunc_(getDataByInternalId(second_pair.second),
                                     getDataByInternalId(curent_pair.second),
                                     dist_func_param_);
                    if (curdist < dist_to_query)
                    {
                        good = false;
                        break;
                    }
                }
                if (good)
                {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list)
            {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }

        linklistsizeint *get_linklist0(tableint internal_id) const
        {
            return (linklistsizeint *)(data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        }

        linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const
        {
            return (linklistsizeint *)(data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        }

        linklistsizeint *get_linklist(tableint internal_id, int level) const
        {
            return (linklistsizeint *)(linkLists_[internal_id] + (level - 1) * size_links_per_element_);
        }

        linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const
        {
            return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
        }

        void markElementToPersist(tableint internal_id)
        {
            std::unique_lock<std::mutex> lock_elements_to_persist(elements_to_persist_lock_);
            elements_to_persist_.insert(internal_id);
        }

        // Writes a link list of an existing element during an update: the selected links first, then the links the list
        // holds now, while there is room. The caller holds the lock of the list. An update must not drop a link it does
        // not need to: it may be the last incoming link of another element, or one just added by another thread.
        void mergeLinkList(linklistsizeint *ll, const std::vector<tableint> &selected, size_t maxSize)
        {
            tableint *data = (tableint *)(ll + 1);
            size_t size = getListCount(ll);
            // The links of the list that the selection does not hold, compacted in place.
            size_t kept = 0;
            for (size_t idx = 0; idx < size; idx++)
            {
                if (std::find(selected.begin(), selected.end(), data[idx]) == selected.end())
                    data[kept++] = data[idx];
            }
            // The selection first (its ids are distinct), then those links, while there is room.
            size_t first = std::min(selected.size(), maxSize);
            kept = std::min(kept, maxSize - first);
            memmove(data + first, data, kept * sizeof(tableint));
            for (size_t idx = 0; idx < first; idx++)
                data[idx] = selected[idx];
            setListCount(ll, first + kept);
        }

        tableint mutuallyConnectNewElement(
            const void *data_point,
            tableint cur_c,
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
            int level,
            bool isUpdate,
            bool mergeElementLinks = true)
        {

            // mark cur_c as dirty
            markElementToPersist(cur_c);

            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsByHeuristic2(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0)
            {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                // lock only during the update
                // because during the addition the lock for cur_c is already acquired
                std::unique_lock<std::mutex> lock(link_list_locks_[cur_c], std::defer_lock);
                if (isUpdate)
                {
                    lock.lock();
                }
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate)
                {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++)
                {
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");
                }
                if (isUpdate && mergeElementLinks)
                {
                    // Keep the links the element already has, while there is room.
                    mergeLinkList(ll_cur, selectedNeighbors, Mcurmax);
                }
                else if (isUpdate)
                {
                    // A reused slot: the links of its old occupant do not belong to the new element.
                    setListCount(ll_cur, selectedNeighbors.size());
                    tableint *data = (tableint *)(ll_cur + 1);
                    for (size_t idx = 0; idx < selectedNeighbors.size(); idx++)
                        data[idx] = selectedNeighbors[idx];
                }
                else
                {
                    setListCount(ll_cur, selectedNeighbors.size());
                    tableint *data = (tableint *)(ll_cur + 1);
                    for (size_t idx = 0; idx < selectedNeighbors.size(); idx++)
                    {
                        if (data[idx])
                            throw std::runtime_error("Possible memory corruption");
                        data[idx] = selectedNeighbors[idx];
                    }
                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++)
            {
                // Note: We may want to lock _elements_to_persist outside the loop. Should profile this to see if it matters.
                markElementToPersist(selectedNeighbors[idx]);

                std::unique_lock<std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *)(ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate)
                {
                    for (size_t j = 0; j < sz_link_list_other; j++)
                    {
                        if (data[j] == cur_c)
                        {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
                if (!is_cur_c_present)
                {
                    if (sz_link_list_other < Mcurmax)
                    {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    }
                    else
                    {
                        // finding the "weakest" element to replace it with the new one
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        // Heuristic:
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++)
                        {
                            candidates.emplace(
                                fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                             dist_func_param_),
                                data[j]);
                        }

                        getNeighborsByHeuristic2(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0)
                        {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                        // Nearest K:
                        /*int indx = -1;
                        for (int j = 0; j < sz_link_list_other; j++) {
                            dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                            if (d > d_max) {
                                indx = j;
                                d_max = d;
                            }
                        }
                        if (indx >= 0) {
                            data[indx] = cur_c;
                        } */
                    }
                }
            }

            return next_closest_entry_point;
        }

        void resizeIndex(size_t new_max_elements)
        {
            if (new_max_elements < cur_element_count)
                throw std::runtime_error("Cannot resize, max element is less than the current number of elements");

            delete visited_list_pool_;
            visited_list_pool_ = new VisitedListPool(1, new_max_elements);

            element_levels_.resize(new_max_elements);

            std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

            // Reallocate base layer
            char *data_level0_memory_new = (char *)index_memory::reallocate(data_level0_memory_, new_max_elements * size_data_per_element_);
            if (data_level0_memory_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
            data_level0_memory_ = data_level0_memory_new;

            // Reallocate length memory
            char *length_memory_new = (char *)index_memory::reallocate(length_memory_, new_max_elements * sizeof(float));
            if (length_memory_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate length memory");
            length_memory_ = length_memory_new;

            // Reallocate all other layers
            char **linkLists_new = (char **)index_memory::reallocate(linkLists_, sizeof(void *) * new_max_elements);
            if (linkLists_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
            linkLists_ = linkLists_new;

            max_elements_ = new_max_elements;
        }

        void saveIndex(const std::string &location)
        {
            std::ofstream output(location, std::ios::binary);
            std::streampos position;

            // IF THIS IS CHANGED: PLEASE MAKE CORRESPONDING MODIFICATIONS TO
            // THE HEADER_FIELDS MACRO.
            writeBinaryPOD(output, offsetLevel0_);
            writeBinaryPOD(output, max_elements_);
            writeBinaryPOD(output, cur_element_count);
            writeBinaryPOD(output, size_data_per_element_);
            writeBinaryPOD(output, label_offset_);
            writeBinaryPOD(output, offsetData_);
            writeBinaryPOD(output, maxlevel_);
            writeBinaryPOD(output, enterpoint_node_);
            writeBinaryPOD(output, maxM_);

            writeBinaryPOD(output, maxM0_);
            writeBinaryPOD(output, M_);
            writeBinaryPOD(output, mult_);
            writeBinaryPOD(output, ef_construction_);

            output.write(data_level0_memory_, cur_element_count * size_data_per_element_);
            output.write(length_memory_, cur_element_count * sizeof(float));

            for (size_t i = 0; i < cur_element_count; i++)
            {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                writeBinaryPOD(output, linkListSize);
                if (linkListSize)
                    output.write(linkLists_[i], linkListSize);
            }
            output.close();
        }

        std::string getHeaderLocation()
        {
            return persist_location_ + "/header.bin";
        }

        std::string getDataLevel0Location()
        {
            return persist_location_ + "/data_level0.bin";
        }

        std::string getLengthLocation()
        {
            return persist_location_ + "/length.bin";
        }

        std::string getLinkListLocation()
        {
            return persist_location_ + "/link_lists.bin";
        }

        // #pragma region PersistentIndex
        void setupPersistentIndexFileHandles()
        {
            // Publish the open state only after all four streams are usable.
            // Locals close already-opened files automatically if a later open fails.
            auto open = [](const std::string &path) {
                std::ofstream stream(path, std::ios::in | std::ios::out | std::ios::binary);
                if (!stream.is_open())
                    throw std::runtime_error("Cannot open file: " + path);
                return stream;
            };
            auto header = open(getHeaderLocation());
            auto data = open(getDataLevel0Location());
            auto length = open(getLengthLocation());
            auto links = open(getLinkListLocation());
            output_header_ = std::move(header);
            output_data_level0_ = std::move(data);
            output_length_ = std::move(length);
            output_link_lists_ = std::move(links);
        }

        void closePersistentIndexFileHandles()
        {
            this->output_header_.close();
            this->output_data_level0_.close();
            this->output_length_.close();
            this->output_link_lists_.close();
        }

        void openPersistentIndex()
        {
            // A persisted index is stored as four files, this function opens them for reading, so that calling processes can manage the file handle
            // utilization themselves. This function is safe to repeatedly call, it will only open the files if they are not already open.
            if (!_persist_file_handles_opened && persist_on_write_)
            {
                setupPersistentIndexFileHandles();
                _persist_file_handles_opened = true;
            }
        }

        void closePersistentIndex()
        {
            if (_persist_file_handles_opened && persist_on_write_)
            {
                closePersistentIndexFileHandles();
                _persist_file_handles_opened = false;
            }
        }

        void initPersistentIndex()
        {
            // A persisted index is stored as four files
            // The latter 3 files are stored seperately so that they can each grow as the index grows
            // 1. The header
            // 2. The data_level_0
            // 3. length_memory_
            // 4. linkLists

            if (!persist_on_write_)
            {
                throw std::runtime_error("initPersistentIndex called for an index that is not set to persist on write");
            }

            // A journal left in the folder belongs to the files of an index that was there before.
            removePersistJournal(persist_location_);

            // Create the file handles for initial write
            std::ofstream output_header(this->getHeaderLocation(), std::ios::binary);
            std::ofstream output_data_level0(this->getDataLevel0Location(), std::ios::binary);
            std::ofstream output_length(this->getLengthLocation(), std::ios::binary);
            std::ofstream output_link_lists(this->getLinkListLocation(), std::ios::binary);

            // Write header
            persistHeader(output_header);

            // Write data_level0
            output_data_level0.seekp(0, std::ios::beg);
            output_data_level0.write(data_level0_memory_, max_elements_ * size_data_per_element_);
            output_data_level0.flush();

            // Write lengths
            output_length.seekp(0, std::ios::beg);
            output_length.write(length_memory_, max_elements_ * sizeof(float));
            output_length.flush();

            // Close file handles
            output_header.close();
            output_data_level0.close();
            output_length.close();
            output_link_lists.close();

            // Create file handles for further writing
            openPersistentIndex();
        }

        void persistHeader(std::ostream &output_header)
        {
            output_header.seekp(0, std::ios::beg);

            #define WRITE_ACTION(field) writeBinaryPOD(output_header, field);
            HEADER_FIELDS(WRITE_ACTION)
            #undef WRITE_ACTION

            output_header.flush();
        }

        // Persistence functions
        unsigned int linkListSizeOf(size_t i) const
        {
            return element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
        }

        // The offset of the link list of element i in link_lists.bin, for i < cur_element_count.
        uint64_t linkListOffset(size_t i)
        {
            if (link_list_offsets_.empty())
                link_list_offsets_.push_back(0);
            while (link_list_offsets_.size() <= i)
            {
                size_t last = link_list_offsets_.size() - 1;
                link_list_offsets_.push_back(link_list_offsets_[last] + sizeof(unsigned int) + linkListSizeOf(last));
            }
            return link_list_offsets_[i];
        }

        void persistDirty()
        {
            if (elements_to_persist_.size() == 0)
            {
                return;
            }

            if (!persist_on_write_)
            {
                throw std::runtime_error("persistDirty called for an index that is not set to persist on write");
            }

            if (!_persist_file_handles_opened)
            {
                throw std::runtime_error("persistDirty called for an index that has not opened its file handles");
            }

            persistHeader(this->output_header_);

            // Note: We could benefit a lot from async IO here. Either via classic POSIX AIO or via libaio
            // Generally, this storage scheme is a bit naive, and we could do a lot better in terms of disk access patterns
            this->output_data_level0_.seekp(0, std::ios::beg);
            for (const auto &id : elements_to_persist_)
            {
                // Write the _data_level0_memory
                // Each element is stored in a contiguous block of size_data_per_element_
                // Where each element is the the size of llist, the llist, the data, and the label
                this->output_data_level0_.seekp(id * size_data_per_element_, this->output_data_level0_.beg);
                this->output_data_level0_.write(data_level0_memory_ + id * size_data_per_element_, size_data_per_element_);
            }
            this->output_data_level0_.flush();

            // Write the dirty lengths
            this->output_length_.seekp(0, std::ios::beg);
            for (const auto &id : elements_to_persist_)
            {
                // Write the _length_memory
                this->output_length_.seekp(id * sizeof(float), this->output_length_.beg);
                writeBinaryPOD(this->output_length_, ((float *)length_memory_)[id]);
            }
            this->output_length_.flush();

            // Write the dirty link lists
            // Each dirty list at its offset, kept between saves, so that a save does not walk every element of the
            // index.
            for (const auto &id : elements_to_persist_)
            {
                if (id >= cur_element_count)
                    break;
                unsigned int linkListSize = linkListSizeOf(id);
                this->output_link_lists_.seekp(linkListOffset(id), std::ios::beg);
                writeBinaryPOD(this->output_link_lists_, linkListSize);
                if (linkListSize)
                    this->output_link_lists_.write(linkLists_[id], linkListSize);
            }
            this->output_link_lists_.flush();

            if (!output_header_.good() || !output_data_level0_.good() ||
                !output_length_.good() || !output_link_lists_.good())
            {
                // Preserve every dirty element and reopen clean streams on retry.
                closePersistentIndex();
                throw std::runtime_error("Failed to persist HNSW index");
            }
            // Durability (fsync) is the caller's responsibility.
            elements_to_persist_.clear();
        }

        std::string getPersistJournalLocation()
        {
            return persist_location_ + "/" + PERSIST_JOURNAL_FILE;
        }

        // The first step of persistDirtyWithJournal: the journal of the bytes that persistDirty would write now.
        // Alone it leaves the files as they are, for tests and tools.
        void writePersistJournal(const std::vector<std::pair<std::string, std::string>> &whole_files = {}, bool sync = false)
        {
            if (!persist_on_write_)
            {
                throw std::runtime_error("writePersistJournal called for an index that is not set to persist on write");
            }

            if (!_persist_file_handles_opened)
            {
                throw std::runtime_error("writePersistJournal called for an index that has not opened its file handles");
            }

            PersistJournalWriter journal(getPersistJournalLocation());
            journalDirty(journal, persistWholeFiles(whole_files));
            // Synced when sync is set, as persistDirtyWithJournal does.
            journal.finish(sync);
        }

        // The first step of a save whose files are written without the lock of the caller: the journal of the bytes
        // that persistDirty would write now, in memory, and the dirty elements taken, so that the elements changed from
        // now on go to the next save. Under the lock of the caller that writes the index, as persistDirty; the
        // second step is persistJournalBytes, and restoreTakenElements gives the elements back when it failed.
        IndexBytes takePersistJournal(const std::vector<std::pair<std::string, std::string>> &whole_files = {})
        {
            return takePersistJournal(persistWholeFiles(whole_files));
        }

        IndexBytes takePersistJournal(const std::vector<PersistWholeFile> &whole_files)
        {
            if (!persist_on_write_)
            {
                throw std::runtime_error("takePersistJournal called for an index that is not set to persist on write");
            }

            PersistJournalLength length;
            journalDirty(length, whole_files);
            PersistJournalBuffer journal;
            journal.reserve(length.size());
            journalDirty(journal, whole_files);
            IndexBytes bytes = journal.finish();
            std::lock_guard<std::mutex> lock(elements_to_persist_lock_);
            taken_elements_ = std::move(elements_to_persist_);
            elements_to_persist_.clear();
            return bytes;
        }

        // The dirty elements of the last journal taken given back, for the next save to write them, after the write of
        // that journal failed. Under the lock of the caller that writes the index.
        void restoreTakenElements()
        {
            std::lock_guard<std::mutex> lock(elements_to_persist_lock_);
            elements_to_persist_.insert(taken_elements_.begin(), taken_elements_.end());
            taken_elements_.clear();
        }

        // The records of the journal of the bytes that persistDirty would write now, to a PersistJournalWriter or a
        // PersistJournalBuffer, without its end.
        template <typename Journal>
        void journalDirty(Journal &journal, const std::vector<PersistWholeFile> &whole_files)
        {
            std::ostringstream header;
            persistHeader(header);
            std::string header_bytes = header.str();
            journal.record(PERSIST_JOURNAL_HEADER, 0, header_bytes.size());
            journal.write(header_bytes.data(), header_bytes.size());

            // Runs of consecutive dirty elements, [first, last), which lie one after the other in each file.
            std::vector<std::pair<size_t, size_t>> runs;
            for (const auto &id : elements_to_persist_)
            {
                if (!runs.empty() && runs.back().second == id)
                    runs.back().second = id + 1;
                else
                    runs.emplace_back(id, id + 1);
            }
            for (const auto &run : runs)
            {
                size_t bytes = (run.second - run.first) * size_data_per_element_;
                journal.record(PERSIST_JOURNAL_DATA_LEVEL0, (uint64_t)run.first * size_data_per_element_, bytes);
                journal.write(data_level0_memory_ + run.first * size_data_per_element_, bytes);
            }
            for (const auto &run : runs)
            {
                size_t bytes = (run.second - run.first) * sizeof(float);
                journal.record(PERSIST_JOURNAL_LENGTH, (uint64_t)run.first * sizeof(float), bytes);
                journal.write(length_memory_ + run.first * sizeof(float), bytes);
            }

            // A link list has no fixed size: an element lies after the lists of all the elements before it, as
            // persistDirty walks them.
            for (const auto &run : runs)
            {
                if (run.first >= cur_element_count)
                    break;
                size_t last = std::min<size_t>(run.second, cur_element_count);
                uint64_t offset = linkListOffset(run.first);
                uint64_t bytes = 0;
                for (size_t j = run.first; j < last; j++)
                    bytes += sizeof(unsigned int) + linkListSizeOf(j);
                journal.record(PERSIST_JOURNAL_LINK_LISTS, offset, bytes);
                for (size_t j = run.first; j < last; j++)
                {
                    unsigned int size = linkListSizeOf(j);
                    journal.writePOD(size);
                    if (size)
                        journal.write(linkLists_[j], size);
                }
            }
            for (const auto &whole : whole_files)
                journal.wholeFile(whole.name, whole.data, whole.size);
        }

        // persistDirty with a journal: the journal of the dirty elements and of the whole files given written first, then
        // persistDirty, then the whole files written in the folder of the index, and
        // the journal removed. A kill in the middle leaves the journal, which applyPersistJournal writes again to all of
        // them at load: the index and the whole files are of the same save.
        void persistDirtyWithJournal(const std::vector<std::pair<std::string, std::string>> &whole_files = {})
        {
            if (elements_to_persist_.size() == 0 && whole_files.empty())
            {
                return;
            }

            // Durable against a power loss and a snapshot of the disk: the
            // journal and the folder that holds it and the files are synced before a file is touched, the files after
            // they are written, and the journal is removed only then. A cut anywhere leaves the files of the save before
            // with a journal torn, which the load discards, or a whole journal, which the load writes again: the index of
            // the save before or of this one, never a mix. Distributed Chroma writes new files and publishes them whole;
            // here that would copy the whole index at every save.
            writePersistJournal(whole_files, true);
            syncPersistDirectory(persist_location_);
            size_t parent = persist_location_.find_last_of('/');
            if (parent != std::string::npos && parent > 0)
                syncPersistDirectory(persist_location_.substr(0, parent));
            persistDirty();
            output_header_.flush();
            for (size_t i = 0; i < 4; i++)
                syncPersistedFile(persist_location_ + "/" + PERSIST_JOURNAL_FILES[i]);
            for (const auto &whole : whole_files)
                writePersistedWholeFile(persist_location_ + "/" + whole.first, whole.second.data(), whole.second.size(), true);
            removePersistJournal(persist_location_, true);
        }

        constexpr size_t calculateHeaderSize() const {
            #define SIZE_ACTION(field) + sizeof(field)
            return 0 HEADER_FIELDS(SIZE_ACTION);
            #undef SIZE_ACTION
        }

        size_t calculateLinkListSize() {
            size_t total_size = 0;
            for (size_t i = 0; i < cur_element_count; i++) {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                total_size += sizeof(linkListSize) + linkListSize;
            }
            return total_size;
        }

        size_t calculateDataLevel0Size() {
            return max_elements_ * size_data_per_element_;
        }

        size_t calculateLengthSize() {
            return max_elements_ * sizeof(float);
        }

        void serializeHeaderToBuffer(char* buffer, size_t buffer_size) {
            char *init_buffer = buffer;
            #define WRITE_ACTION(field) \
                do { memcpy(buffer, &(field), sizeof(field)); buffer += sizeof(field); } while (0);
            HEADER_FIELDS(WRITE_ACTION)
            #undef WRITE_ACTION
        }

        void serializeDataLevel0ToBuffer(char* buffer, size_t buffer_size) {
            memcpy(buffer, data_level0_memory_, max_elements_ * size_data_per_element_);
        }

        void serializeLengthToBuffer(char* buffer, size_t buffer_size) {
            memcpy(buffer, length_memory_, max_elements_ * sizeof(float));
        }

        void serializeLinkListsToBuffer(char* buffer, size_t buffer_size) {
            for (size_t i = 0; i < cur_element_count; i++) {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                memcpy(buffer, &linkListSize, sizeof(linkListSize));
                buffer += sizeof(linkListSize);
                if (linkListSize) {
                    memcpy(buffer, linkLists_[i], linkListSize);
                    buffer += linkListSize;
                }
            }
        }

        // Functions for Rust to query required buffer sizes
        size_t getRequiredHeaderSize() const {
            return calculateHeaderSize();
        }
        
        size_t getRequiredDataLevel0Size() {
            return calculateDataLevel0Size();
        }
        
        size_t getRequiredLengthSize() {
            return calculateLengthSize();
        }
        
        size_t getRequiredLinkListSize() {
            return calculateLinkListSize();
        }
        
        // Serialize to externally provided buffers (from Rust)
        HnswDataMut* serializeToHnswData(HnswDataMut* hnsw_data) {
            // Verify buffer sizes match requirements
            if (hnsw_data->header_size < calculateHeaderSize()) {
                throw std::runtime_error("Header buffer too small");
            }
            if (hnsw_data->data_level0_size < calculateDataLevel0Size()) {
                throw std::runtime_error("Data level0 buffer too small");
            }
            if (hnsw_data->length_size < calculateLengthSize()) {
                throw std::runtime_error("Length buffer too small");
            }
            if (hnsw_data->link_list_size < calculateLinkListSize()) {
                throw std::runtime_error("Link list buffer too small");
            }
            
            // Serialize to the provided buffers
            serializeHeaderToBuffer(hnsw_data->header_buffer, hnsw_data->header_size);
            serializeDataLevel0ToBuffer(hnsw_data->data_level0_buffer, hnsw_data->data_level0_size);
            serializeLengthToBuffer(hnsw_data->length_buffer, hnsw_data->length_size);
            serializeLinkListsToBuffer(hnsw_data->link_list_buffer, hnsw_data->link_list_size);
            
            return hnsw_data;
        }

        void readPersistedIndexFromStreams(SpaceInterface<dist_t> *s, 
                                           InputPersistenceStreams& input_streams,
                                           size_t max_elements_i = 0)
        {
            auto& input_header = *input_streams.header_stream;
            auto& input_data_level0 = *input_streams.data_level0_stream;
            auto& input_length = *input_streams.length_stream;
            auto& input_link_list = *input_streams.link_list_stream;
            
            if (!input_header.good())
                throw std::runtime_error("Header stream is not in good state");

            // Read the header
            int persisted_version;
            readBinaryPOD(input_header, persisted_version);
            // For now, version is a simple equality check, we may add backwards compatibility later
            if (persisted_version != PERSISTENCE_VERSION)
                throw std::runtime_error("Cannot read persisted index: wrong persistence version");

            readBinaryPOD(input_header, offsetLevel0_);
            readBinaryPOD(input_header, max_elements_);
            readBinaryPOD(input_header, cur_element_count);

            size_t max_elements = max_elements_i;
            if (max_elements < cur_element_count)
                max_elements = max_elements_;
            max_elements_ = max_elements;
            readBinaryPOD(input_header, size_data_per_element_);
            readBinaryPOD(input_header, label_offset_);
            readBinaryPOD(input_header, offsetData_);
            readBinaryPOD(input_header, maxlevel_);
            readBinaryPOD(input_header, enterpoint_node_);

            readBinaryPOD(input_header, maxM_);
            readBinaryPOD(input_header, maxM0_);
            readBinaryPOD(input_header, M_);
            readBinaryPOD(input_header, mult_);
            readBinaryPOD(input_header, ef_construction_);

            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();

            // Read data_level0_memory_
            if (!input_data_level0.good())
                throw std::runtime_error("Data level0 stream is not in good state");

            data_level0_memory_ = (char *)index_memory::allocate(max_elements * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadPersistedIndex failed to allocate level0");
            input_data_level0.read(data_level0_memory_, max_elements * size_data_per_element_);

            // Read length_memory_
            if (!input_length.good())
                throw std::runtime_error("Length stream is not in good state");

            length_memory_ = (char *)index_memory::allocate(max_elements * sizeof(float));
            if (length_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadPersistedIndex failed to allocate length_memory_");
            input_length.read(length_memory_, max_elements * sizeof(float));

            // Read the linkLists
            if (!input_link_list.good())
                throw std::runtime_error("Link list stream is not in good state");
            loadLinkLists(input_link_list);

            loadDeleted();
            return;
        }

        void loadPersistedIndex(SpaceInterface<dist_t> *s, size_t max_elements_i = 0)
        {
            std::ifstream input_header(this->getHeaderLocation(), std::ios::binary);
            if (!input_header.is_open())
                throw std::runtime_error("Cannot open header file");

            std::ifstream input_data_level0(this->getDataLevel0Location(), std::ios::binary);
            if (!input_data_level0.is_open())
                throw std::runtime_error("Cannot open data_level0 file");

            std::ifstream input_length(this->getLengthLocation(), std::ios::binary);
            if (!input_length.is_open())
                throw std::runtime_error("Cannot open length file");

            std::ifstream input_link_list(this->getLinkListLocation(), std::ios::binary);
            if (!input_link_list.is_open())
                throw std::runtime_error("Cannot open link list file");

            {
                InputPersistenceStreams input_streams = {
                    std::make_shared<std::ifstream>(std::move(input_header)),
                    std::make_shared<std::ifstream>(std::move(input_data_level0)),
                    std::make_shared<std::ifstream>(std::move(input_length)),
                    std::make_shared<std::ifstream>(std::move(input_link_list))
                };

                readPersistedIndexFromStreams(s, input_streams, max_elements_i);
            }

            openPersistentIndex();
        }

        void loadPersistedIndexFromMemory(SpaceInterface<dist_t> *s,
                                          const HnswDataView &buffers,
                                          size_t max_elements_i = 0)
        {   
            // This function expects null-terminated C-style strings as per the memory
            // Create streams from the extracted data

            InputPersistenceStreams input_streams = {
                std::make_shared<memistream>(buffers.header_buffer, buffers.header_size),
                std::make_shared<memistream>(buffers.data_level0_buffer, buffers.data_level0_size),
                std::make_shared<memistream>(buffers.length_buffer, buffers.length_size),
                std::make_shared<memistream>(buffers.link_list_buffer, buffers.link_list_size)
            };
            
            readPersistedIndexFromStreams(s, input_streams, max_elements_i);
        }

        // #pragma endregion

        void loadLinkLists(std::istream &input_link_list)
        {
            // Init link lists / visited lists pool
            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);

            std::vector<std::mutex>(max_elements_).swap(link_list_locks_);
            std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);

            visited_list_pool_ = new VisitedListPool(1, max_elements_);

            linkLists_ = (char **)index_memory::allocate(sizeof(void *) * max_elements_);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: loadPersistedIndex failed to allocate linklists");
            element_levels_ = std::vector<int>(max_elements_);
            link_list_offsets_.clear();
            revSize_ = 1.0 / mult_;
            ef_ = 10;
            for (size_t i = 0; i < cur_element_count; i++)
            {
                label_lookup_[getExternalLabel(i)] = i;
                unsigned int linkListSize;
                readBinaryPOD(input_link_list, linkListSize);
                if (linkListSize == 0)
                {
                    element_levels_[i] = 0;
                    linkLists_[i] = nullptr;
                }
                else
                {
                    element_levels_[i] = linkListSize / size_links_per_element_;
                    linkLists_[i] = (char *)malloc(linkListSize);
                    if (linkLists_[i] == nullptr)
                        throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                    input_link_list.read(linkLists_[i], linkListSize);
                }
            }
        }

        void loadDeleted()
        {
            for (size_t i = 0; i < cur_element_count; i++)
            {
                if (isMarkedDeleted(i))
                {
                    num_deleted_ += 1;
                    if (allow_replace_deleted_)
                        deleted_elements.insert(i);
                }
            }
        }

        void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i = 0)
        {
            std::ifstream input(location, std::ios::binary);

            if (!input.is_open())
                throw std::runtime_error("Cannot open file");

            // get file size:
            input.seekg(0, input.end);
            std::streampos total_filesize = input.tellg();
            input.seekg(0, input.beg);

            readBinaryPOD(input, offsetLevel0_);
            readBinaryPOD(input, max_elements_);
            readBinaryPOD(input, cur_element_count);

            size_t max_elements = max_elements_i;
            if (max_elements < cur_element_count)
                max_elements = max_elements_;
            max_elements_ = max_elements;
            readBinaryPOD(input, size_data_per_element_);
            readBinaryPOD(input, label_offset_);
            readBinaryPOD(input, offsetData_);
            readBinaryPOD(input, maxlevel_);
            readBinaryPOD(input, enterpoint_node_);

            readBinaryPOD(input, maxM_);
            readBinaryPOD(input, maxM0_);
            readBinaryPOD(input, M_);
            readBinaryPOD(input, mult_);
            readBinaryPOD(input, ef_construction_);

            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();

            auto pos = input.tellg();

            /// Optional - check if index is ok:
            input.seekg(cur_element_count * size_data_per_element_ + cur_element_count * sizeof(float), input.cur);
            for (size_t i = 0; i < cur_element_count; i++)
            {
                if (input.tellg() < 0 || input.tellg() >= total_filesize)
                {
                    throw std::runtime_error("Index seems to be corrupted or unsupported");
                }

                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize != 0)
                {
                    input.seekg(linkListSize, input.cur);
                }
            }

            // throw exception if it either corrupted or old index
            if (input.tellg() != total_filesize)
                throw std::runtime_error("Index seems to be corrupted or unsupported");

            input.clear();
            /// Optional check end

            input.seekg(pos, input.beg);

            data_level0_memory_ = (char *)index_memory::allocate(max_elements * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
            input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

            length_memory_ = (char *)index_memory::allocate(max_elements * sizeof(float));
            if (length_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate length_memory_");
            input.read(length_memory_, cur_element_count * sizeof(float));

            loadLinkLists(input);
            loadDeleted();

            input.close();

            return;
        }

        std::pair<size_t, size_t> getLabelCounts() const
        {
            size_t non_deleted_labels = 0;
            size_t deleted_labels = 0;
            std::unique_lock<std::mutex> label_lock(label_lookup_lock);
            for (auto it = label_lookup_.begin(); it != label_lookup_.end(); ++it)
            {
                if (!isMarkedDeleted(it->second))
                {
                    non_deleted_labels += 1;
                }
                else
                {
                    deleted_labels += 1;
                }
            }
            return std::make_pair(non_deleted_labels, deleted_labels);
        }

        // Get all labels, segregated by deleted and non deleted.
        std::pair<std::vector<labeltype>, std::vector<labeltype>> getAllLabels() const
        {
            std::vector<labeltype> labels;
            std::vector<labeltype> deleted_labels;
            std::unique_lock<std::mutex> label_lock(label_lookup_lock);
            for (auto it = label_lookup_.begin(); it != label_lookup_.end(); ++it)
            {
                if (!isMarkedDeleted(it->second))
                {
                    labels.push_back(it->first);
                }
                else
                {
                    deleted_labels.push_back(it->first);
                }
            }
            return std::make_pair(labels, deleted_labels);
        }

        template <typename data_t>
        std::vector<data_t> getDataByLabel(labeltype label) const
        {
            // lock all operations with element by label
            std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end() || isMarkedDeleted(search->second))
            {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            lock_table.unlock();

            char *data_ptrv = getDataByInternalId(internalId);
            float length = 1.0;
            if (normalize_)
            {
                length = ((float *)length_memory_)[internalId];
            }
            size_t dim = *((size_t *)dist_func_param_);
            std::vector<data_t> data;
            data_t *data_ptr = (data_t *)data_ptrv;
            for (int i = 0; i < dim; i++)
            {
                if (normalize_)
                {
                    data.push_back(*data_ptr * length);
                }
                else
                {
                    data.push_back(*data_ptr);
                }
                data_ptr += 1;
            }
            return data;
        }

        /*
         * Marks an element with the given label deleted, does NOT really change the current graph.
         */
        void markDelete(labeltype label)
        {
            // lock all operations with element by label
            std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end())
            {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            lock_table.unlock();

            markDeletedInternal(internalId);
            markElementToPersist(internalId);
        }

        /*
         * Uses the last 16 bits of the memory for the linked list size to store the mark,
         * whereas maxM0_ has to be limited to the lower 16 bits, however, still large enough in almost all cases.
         */
        void markDeletedInternal(tableint internalId)
        {
            assert(internalId < cur_element_count);
            if (!isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
                *ll_cur |= DELETE_MARK;
                num_deleted_ += 1;
                if (allow_replace_deleted_)
                {
                    std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
                    deleted_elements.insert(internalId);
                }
            }
            else
            {
                throw std::runtime_error("The requested to delete element is already deleted");
            }
        }

        /*
         * Removes the deleted mark of the node, does NOT really change the current graph.
         *
         * Note: the method is not safe to use when replacement of deleted elements is enabled,
         *  because elements marked as deleted can be completely removed by addPoint
         */
        void unmarkDelete(labeltype label)
        {
            // lock all operations with element by label
            std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end())
            {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            lock_table.unlock();

            unmarkDeletedInternal(internalId);
            markElementToPersist(internalId);
        }

        /*
         * Remove the deleted mark of the node.
         */
        void unmarkDeletedInternal(tableint internalId)
        {
            assert(internalId < cur_element_count);
            if (isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
                *ll_cur &= ~DELETE_MARK;
                num_deleted_ -= 1;
                if (allow_replace_deleted_)
                {
                    std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
                    deleted_elements.erase(internalId);
                }
            }
            else
            {
                throw std::runtime_error("The requested to undelete element is not deleted");
            }
        }

        /*
         * Checks the first 16 bits of the memory to see if the element is marked deleted.
         */
        bool isMarkedDeleted(tableint internalId) const
        {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
            return *ll_cur & DELETE_MARK;
        }

        unsigned short int getListCount(linklistsizeint *ptr) const
        {
            return *((unsigned short int *)ptr);
        }

        void setListCount(linklistsizeint *ptr, unsigned short int size) const
        {
            *((unsigned short int *)(ptr)) = *((unsigned short int *)&size);
        }

        /*
         * Adds point. Updates the point if it is already in the index.
         * If replacement of deleted elements is enabled: replaces previously deleted point if any, updating it with new point
         */
        void addPoint(const void *data_point, labeltype label, bool replace_deleted = false)
        {
            if ((allow_replace_deleted_ == false) && (replace_deleted == true))
            {
                throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
            }

            // lock all operations with element by label
            std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));
            if (!replace_deleted)
            {
                addPoint(data_point, label, -1);
                return;
            }
            // check if there is vacant place
            tableint internal_id_replaced;
            std::unique_lock<std::mutex> lock_deleted_elements(deleted_elements_lock);
            bool is_vacant_place = !deleted_elements.empty();
            if (is_vacant_place)
            {
                internal_id_replaced = *deleted_elements.begin();
                deleted_elements.erase(internal_id_replaced);
            }
            lock_deleted_elements.unlock();

            // if there is no vacant place then add or update point
            // else add point to vacant place
            if (!is_vacant_place)
            {
                addPoint(data_point, label, -1);
            }
            else
            {
                // we assume that there are no concurrent operations on deleted element
                labeltype label_replaced = getExternalLabel(internal_id_replaced);
                setExternalLabel(internal_id_replaced, label);

                std::unique_lock<std::mutex> lock_table(label_lookup_lock);
                label_lookup_.erase(label_replaced);
                label_lookup_[label] = internal_id_replaced;
                lock_table.unlock();

                unmarkDeletedInternal(internal_id_replaced);
                // The slot keeps the link lists of its old occupant: the new element must not take them as its own.
                updatePoint(data_point, internal_id_replaced, 1.0, false);
            }
        }

        // keepElementLinks: false when the slot of a deleted element is reused, whose own links belong to the old element.
        void updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability, bool keepElementLinks = true)
        {
            const void *newPoint = dataPoint;

            size_t dim = *((size_t *)dist_func_param_);
            std::vector<float> norm_array(dim);
            if (normalize_)
            {
                float length = normalize_vector((float *)dataPoint, norm_array.data(), dim);
                void *lengthPtr = length_memory_ + internalId * sizeof(float);
                memcpy(length_memory_ + internalId * sizeof(float), &length, sizeof(float));
                newPoint = norm_array.data();
            }
            // update the feature vector associated with existing point with new vector
            memcpy(getDataByInternalId(internalId), newPoint, data_size_);
            // Isolated points may return without updating any graph links.
            // Both the vector and its normalization length still need saving.
            markElementToPersist(internalId);

            int maxLevelCopy = maxlevel_;
            tableint entryPointCopy = enterpoint_node_;
            // If point to be updated is entry point and graph just contains single element then just return.
            if (entryPointCopy == internalId && cur_element_count == 1)
                return;

            int elemLevel = element_levels_[internalId];
            std::uniform_real_distribution<float> distribution(0.0, 1.0);
            for (int layer = 0; layer <= elemLevel; layer++)
            {
                std::unordered_set<tableint> sCand;
                std::unordered_set<tableint> sNeigh;
                std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
                if (listOneHop.size() == 0)
                    continue;

                sCand.insert(internalId);

                for (auto &&elOneHop : listOneHop)
                {
                    sCand.insert(elOneHop);

                    if (distribution(update_probability_generator_) > updateNeighborProbability)
                        continue;

                    sNeigh.insert(elOneHop);

                    std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                    for (auto &&elTwoHop : listTwoHop)
                    {
                        sCand.insert(elTwoHop);
                    }
                }

                for (auto &&neigh : sNeigh)
                {
                    // if (neigh == internalId)
                    //     continue;

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1; // sCand guaranteed to have size >= 1
                    size_t elementsToKeep = std::min(ef_construction_, size);
                    for (auto &&cand : sCand)
                    {
                        if (cand == neigh)
                            continue;

                        dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                        if (candidates.size() < elementsToKeep)
                        {
                            candidates.emplace(distance, cand);
                        }
                        else
                        {
                            if (distance < candidates.top().first)
                            {
                                candidates.pop();
                                candidates.emplace(distance, cand);
                            }
                        }
                    }

                    // Retrieve neighbours using heuristic and set connections.
                    getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

                    std::vector<tableint> selected;
                    selected.reserve(candidates.size());
                    while (candidates.size() > 0)
                    {
                        selected.push_back(candidates.top().second);
                        candidates.pop();
                    }
                    // The closest first, then the links the neighbor holds now, while there is room.
                    std::reverse(selected.begin(), selected.end());
                    markElementToPersist(neigh);
                    {
                        std::unique_lock<std::mutex> lock(link_list_locks_[neigh]);
                        mergeLinkList(get_linklist_at_level(neigh, layer), selected, layer == 0 ? maxM0_ : maxM_);
                    }
                }
            }

            repairConnectionsForUpdate(newPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy, keepElementLinks);
        }

        void repairConnectionsForUpdate(
            const void *dataPoint,
            tableint entryPointInternalId,
            tableint dataPointInternalId,
            int dataPointLevel,
            int maxLevel,
            bool keepElementLinks = true)
        {
            tableint currObj = entryPointInternalId;
            if (dataPointLevel < maxLevel)
            {
                dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxLevel; level > dataPointLevel; level--)
                {
                    bool changed = true;
                    while (changed)
                    {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock<std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist_at_level(currObj, level);
                        int size = getListCount(data);
                        tableint *datal = (tableint *)(data + 1);
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
                        for (int i = 0; i < size; i++)
                        {
#ifdef USE_SSE
                            _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
#endif
                            tableint cand = datal[i];
                            dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist)
                            {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            if (dataPointLevel > maxLevel)
                throw std::runtime_error("Level of item to be updated cannot be bigger than max level");

            for (int level = dataPointLevel; level >= 0; level--)
            {
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                    currObj, dataPoint, level);

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
                while (topCandidates.size() > 0)
                {
                    if (topCandidates.top().second != dataPointInternalId)
                        filteredTopCandidates.push(topCandidates.top());

                    topCandidates.pop();
                }

                // Since element_levels_ is being used to get `dataPointLevel`, there could be cases where `topCandidates` could just contains entry point itself.
                // To prevent self loops, the `topCandidates` is filtered and thus can be empty.
                if (filteredTopCandidates.size() > 0)
                {
                    bool epDeleted = isMarkedDeleted(entryPointInternalId);
                    if (epDeleted)
                    {
                        filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                        if (filteredTopCandidates.size() > ef_construction_)
                            filteredTopCandidates.pop();
                    }

                    currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true, keepElementLinks);
                }
                else if (!keepElementLinks)
                {
                    // No other element to link to: a reused slot must not keep the links of the element it replaced.
                    std::unique_lock<std::mutex> lock(link_list_locks_[dataPointInternalId]);
                    setListCount(get_linklist_at_level(dataPointInternalId, level), 0);
                }
            }
        }

        std::vector<tableint> getConnectionsWithLock(tableint internalId, int level)
        {
            std::unique_lock<std::mutex> lock(link_list_locks_[internalId]);
            unsigned int *data = get_linklist_at_level(internalId, level);
            int size = getListCount(data);
            std::vector<tableint> result(size);
            tableint *ll = (tableint *)(data + 1);
            memcpy(result.data(), ll, size * sizeof(tableint));
            return result;
        }

        tableint addPoint(const void *data_point, labeltype label, int level)
        {
            tableint cur_c = 0;
            {
                // Checking if the element with the same label already exists
                // if so, updating it *instead* of creating a new element.
                std::unique_lock<std::mutex> lock_table(label_lookup_lock);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end())
                {
                    tableint existingInternalId = search->second;
                    if (allow_replace_deleted_)
                    {
                        if (isMarkedDeleted(existingInternalId))
                        {
                            throw std::runtime_error("Can't use addPoint to update deleted elements if replacement of deleted elements is enabled.");
                        }
                    }
                    lock_table.unlock();

                    if (isMarkedDeleted(existingInternalId))
                    {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);

                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_)
                {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                }

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            std::unique_lock<std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;

            std::unique_lock<std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;

            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            // Initialisation of the data and label and if appropriate the length
            const void *normalized_vector = data_point;
            size_t dim = *((size_t *)dist_func_param_);
            std::vector<float> norm_array(dim);
            if (normalize_)
            {
                float length = normalize_vector((float *)data_point, norm_array.data(), dim);
                void *lengthPtr = length_memory_ + cur_c * sizeof(float);
                memcpy(length_memory_ + cur_c * sizeof(float), &length, sizeof(float));
                normalized_vector = norm_array.data();
            }
            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), normalized_vector, data_size_);

            if (curlevel)
            {
                linkLists_[cur_c] = (char *)malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1)
            {
                if (curlevel < maxlevelcopy)
                {
                    dist_t curdist = fstdistfunc_(normalized_vector, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--)
                    {
                        bool changed = true;
                        while (changed)
                        {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock<std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj, level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *)(data + 1);
                            for (int i = 0; i < size; i++)
                            {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(normalized_vector, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist)
                                {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--)
                {
                    if (level > maxlevelcopy || level < 0) // possible?
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                        currObj, normalized_vector, level);
                    if (epDeleted)
                    {
                        top_candidates.emplace(fstdistfunc_(normalized_vector, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElement(normalized_vector, cur_c, top_candidates, level, false);
                }
            }
            else
            {
                // Do nothing for the first element
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

                // mark cur_c as dirty
                markElementToPersist(cur_c);
            }

            // Releasing lock for the maximum level
            if (curlevel > maxlevelcopy)
            {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        }

        std::priority_queue<std::pair<dist_t, labeltype>>
        searchKnn(const void *query_data, size_t k, BaseFilterFunctor *isIdAllowed = nullptr) const
        {
            std::priority_queue<std::pair<dist_t, labeltype>> result;
            if (cur_element_count == 0)
                return result;

            tableint currObj = enterpoint_node_;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

            for (int level = maxlevel_; level > 0; level--)
            {
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    unsigned int *data;
                    data = (unsigned int *)get_linklist(currObj, level);
                    int size = getListCount(data);
                    metric_hops++;
                    metric_distance_computations += size;

                    tableint *datal = (tableint *)(data + 1);
                    for (int i = 0; i < size; i++)
                    {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                        if (d < curdist)
                        {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            if (num_deleted_)
            {
                top_candidates = searchBaseLayerST<true, true>(
                    currObj, query_data, std::max(ef_, k), isIdAllowed);
            }
            else
            {
                top_candidates = searchBaseLayerST<false, true>(
                    currObj, query_data, std::max(ef_, k), isIdAllowed);
            }

            while (top_candidates.size() > k)
            {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0)
            {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        }

        void checkIntegrity()
        {
            int connections_checked = 0;
            std::vector<int> inbound_connections_num(cur_element_count, 0);
            for (int i = 0; i < cur_element_count; i++)
            {
                for (int l = 0; l <= element_levels_[i]; l++)
                {
                    linklistsizeint *ll_cur = get_linklist_at_level(i, l);
                    int size = getListCount(ll_cur);
                    tableint *data = (tableint *)(ll_cur + 1);
                    std::unordered_set<tableint> s;
                    for (int j = 0; j < size; j++)
                    {
                        if (data[j] < 0 || data[j] >= cur_element_count || data[j] == i)
                            throw std::runtime_error("HNSW Integrity failure: invalid neighbor index");
                        inbound_connections_num[data[j]]++;
                        s.insert(data[j]);
                        connections_checked++;
                    }
                    if (s.size() != size)
                        throw std::runtime_error("HNSW Integrity failure: duplicate neighbor index");
                }
            }
            if (cur_element_count > 1)
            {
                int min1 = INT_MAX, max1 = 0;
                for (int i = 0; i < cur_element_count; i++)
                {
                    if (isMarkedDeleted(i))
                        continue;
                    assert(inbound_connections_num[i] > 0);
                    min1 = std::min(inbound_connections_num[i], min1);
                    max1 = std::max(inbound_connections_num[i], max1);
                }
                std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
            }
            std::cout << "integrity ok, checked " << connections_checked << " connections\n";
        }
    };
} // namespace hnswlib
