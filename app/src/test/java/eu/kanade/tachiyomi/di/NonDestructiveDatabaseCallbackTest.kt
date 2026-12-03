package eu.kanade.tachiyomi.di

import android.database.Cursor
import androidx.sqlite.db.SupportSQLiteDatabase
import app.cash.sqldelight.db.AfterVersion
import app.cash.sqldelight.db.QueryResult
import app.cash.sqldelight.db.SqlDriver
import app.cash.sqldelight.db.SqlSchema
import io.kotest.matchers.collections.shouldHaveSize
import io.kotest.matchers.shouldBe
import io.kotest.matchers.string.shouldContain
import io.mockk.every
import io.mockk.just
import io.mockk.mockk
import io.mockk.runs
import io.mockk.verify
import org.junit.jupiter.api.Test

class NonDestructiveDatabaseCallbackTest {

    private val dummySchema = object : SqlSchema<QueryResult.Value<Unit>> {
        override val version: Long = 5L
        override fun create(driver: SqlDriver) = QueryResult.Unit
        override fun migrate(
            driver: SqlDriver,
            oldVersion: Long,
            newVersion: Long,
            vararg callbacks: AfterVersion,
        ) = QueryResult.Unit
    }

    @Test
    fun `onDowngrade preserves tables without throwing or issuing destructive SQL`() {
        val db = mockk<SupportSQLiteDatabase>()
        val warnings = mutableListOf<String>()
        val callback = NonDestructiveDatabaseCallback(dummySchema) { warnings += it }

        callback.onDowngrade(db, oldVersion = 5, newVersion = 4)

        warnings.shouldHaveSize(1)
        warnings.single() shouldContain "5 to 4"
        verify(exactly = 0) { db.execSQL(any()) }
        verify(exactly = 0) { db.execSQL(any(), any()) }
    }

    @Test
    fun `onOpen configures WAL, foreign keys, and synchronous pragmas and closes cursors`() {
        val db = mockk<SupportSQLiteDatabase>()
        val cursor = mockk<Cursor>()
        every { cursor.moveToFirst() } returns true
        every { cursor.close() } just runs
        every { db.query(any<String>()) } returns cursor
        val callback = NonDestructiveDatabaseCallback(dummySchema) {}

        callback.onOpen(db)

        verify { db.query("PRAGMA foreign_keys = ON") }
        verify { db.query("PRAGMA journal_mode = WAL") }
        verify { db.query("PRAGMA synchronous = NORMAL") }
        verify(exactly = 3) { cursor.close() }
    }
}
